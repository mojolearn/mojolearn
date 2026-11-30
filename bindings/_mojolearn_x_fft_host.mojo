# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for `_mojolearn_x_fft` (`mojolearn.fft`, lane fft-1, 2026-11-29; release family fft). HOST ONLY:
no DeviceContext, no kernel launch. The GPU binding's export names and contract: `x_fft_call` is the same door
(bindings/x_fft_door.mojo), `x_fft_run` runs the host column (x_fft/host/fft_host.mojo: the same bodies, split
across the host's cores). It routes `_mojolearn_x_fft` on a CPU-only install and serves device="cpu" beside a GPU
set. The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1) is x_fft/host/fft_host.mojo `X_FFT_HOST_SABOTAGE`.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.x_fft_door import x_fft_prepare, x_fft_finish, x_fft_python_error, x_fft_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from x_fft.fft_plan import fft_program_read
from x_fft.host.fft_host import fft_run_host, X_FFT_HOST_SABOTAGE


def x_fft_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN on the host column: the program of `count` Int64 words at address `words`."""
    var program = fft_program_read(Int(py=words), Int(py=count))
    with GILReleased(Python()):
        fft_run_host(program)
    return PythonObject(None)


def x_fft_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_fft_call(op, args, context)` on the host column (lane fft-2: UNPACK, RUN here with the GIL released,
    PACK; no second Python call unless the call's mode is another image's). The spherical tables are host memory
    already: no lease."""
    try:
        var job = x_fft_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var program = fft_program_read(job.words_addr(), len(job.words))
                with GILReleased(Python()):
                    fft_run_host(program)
            else:
                x_fft_run_elsewhere(job)
        return x_fft_finish(job^).steal_data()
    except error:
        return x_fft_python_error(error)


def x_fft_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_fft_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_fft_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_fft host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_fft_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(X_FFT_HOST_SABOTAGE)


def x_fft_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_fft_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_fft_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_fft_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_fft_host")
        m.def_function[x_fft_host_numeric_mode_binding]("x_fft_host_numeric_mode")
        m.def_function[x_fft_host_vendor_binding]("x_fft_host_vendor")
        m.def_function[x_fft_host_column_binding]("x_fft_host_column")
        m.def_function[x_fft_host_sabotage_binding]("x_fft_host_sabotage")
        # The borrowed-buffer pin type the door allocates for a foreign exporter (a NumPy input): attached to the
        # process's one type object when the classical host registered it first, added here otherwise
        # (bindings/admitted_input_unpack.mojo `register_admitted_buffer_pin`, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_fft_c, "x_fft_call")
        m.def_function[x_fft_run_binding]("x_fft_run")
        m.def_function[x_fft_numeric_mode_binding]("x_fft_numeric_mode")
        m.def_function[x_fft_vendor_binding]("x_fft_vendor")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_fft_host: ", e))
