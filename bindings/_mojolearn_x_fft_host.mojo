# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for `_mojolearn_x_fft` (`mojolearn.fft`, lane fft-1, 2026-11-29; release family fft). HOST ONLY:
no DeviceContext, no kernel launch. The GPU binding's export names and contract: `x_fft_call` is the same door
(bindings/x_fft_door.mojo), `fft_native_api_v1` (x_fft/host/native_entry.mojo, operation 0) runs the host column for
a GPU image's door (x_fft/host/fft_host.mojo: the same bodies, split across the host's cores), and `x_fft_run` runs
the same body by name for the build gate only. It routes `_mojolearn_x_fft` on a CPU-only install and serves device="cpu" beside a GPU
set. The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1) is x_fft/host/fft_host.mojo `X_FFT_HOST_SABOTAGE`.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from bindings.x_fft_door import x_fft_prepare, x_fft_finish, x_fft_python_error, x_fft_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from x_fft.fft_plan import fft_program_read
from x_fft.host.fft_host import fft_run_host, X_FFT_HOST_SABOTAGE
from x_fft.host.native_entry import FFT_HOST_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


def x_fft_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN on the host column: the program of `count` Int64 words at address `words`. The build gate's probe; a door
    reaches this image through its `fft_native_api_v1` table instead."""
    var program = fft_program_read(Int(py=words), Int(py=count))
    with GILReleased(Python()):
        fft_run_host(program)
    return PythonObject(None)


def fft_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (x_fft/host/native_entry.mojo) as a descriptor capsule."""
    var api = FFT_HOST_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def x_fft_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_fft_call(op, args, context)` on the host column (lane fft-2: UNPACK, RUN here with the GIL released,
    PACK; another image's typed table when the call's mode is that image's). The spherical tables are host memory
    already: no lease."""
    try:
        var job = x_fft_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var program = fft_program_read(job.words_addr(), len(job.words))
                try:
                    with GILReleased(Python()):
                        fft_run_host(program)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = job
                    raise released_error^
            else:
                x_fft_run_elsewhere(job)
        return x_fft_finish(job^).steal_data()
    except error:
        return x_fft_python_error(error)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_fft_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_fft_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_fft_host")
        m.def_function[entry_numeric_mode]("x_fft_host_numeric_mode")
        m.def_function[entry_host_vendor]("x_fft_host_vendor")
        m.def_function[entry_host_column]("x_fft_host_column")
        m.def_function[entry_flag[X_FFT_HOST_SABOTAGE]]("x_fft_host_sabotage")
        # The borrowed-buffer pin type the door allocates for a foreign exporter (a NumPy input): attached to the
        # process's one type object when the classical host registered it first, added here otherwise
        # (bindings/admitted_input_unpack.mojo `register_admitted_buffer_pin`, once per process either way).
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_fft_c, "x_fft_call")
        m.def_function[x_fft_run_binding]("x_fft_run")
        m.def_function[fft_native_api_v1_binding]("fft_native_api_v1")
        m.def_function[entry_numeric_mode]("x_fft_numeric_mode")
        m.def_function[entry_host_vendor]("x_fft_vendor")
        # The pin's owner inspection needs the finalized type (bindings/admitted_buffer_pin_owner_unpack.mojo); once per import.
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_fft_host: ", e))
