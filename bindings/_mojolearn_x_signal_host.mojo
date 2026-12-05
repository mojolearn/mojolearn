# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for `_mojolearn_x_signal` (`mojolearn.signal`, lane nf-signal, 2026-12-01; release family signal).
HOST ONLY: no DeviceContext, no kernel launch. The GPU binding's export names and contract: `x_signal_call` is the
same door (bindings/signal_door.mojo), `signal_native_api_v1` (signal/host/native_entry.mojo, operation 0) runs the
host column for a GPU image's door (signal/host/sig_host.mojo: the same bodies, split across the host's cores), and
`x_signal_run` runs the same body by name for the build gate only. It routes `_mojolearn_x_signal` on a CPU-only install and serves
device="cpu" beside a GPU set. The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1) is signal/host/sig_host.mojo
`X_SIGNAL_HOST_SABOTAGE`.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_host_vendor, entry_host_column, entry_flag
from bindings.signal_door import x_signal_prepare, x_signal_finish, x_signal_python_error, x_signal_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from signal.host.sig_host import sig_run_host_words, X_SIGNAL_HOST_SABOTAGE
from signal.host.native_entry import SIGNAL_HOST_NATIVE_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule


def x_signal_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN on the host column: the program of `count` Int64 words at address `words`. The build gate's probe; a
    door reaches this image through its `signal_native_api_v1` table instead."""
    var addr = Int(py=words)
    var length = Int(py=count)
    with GILReleased(Python()):
        sig_run_host_words(addr, length)
    return PythonObject(None)


def signal_native_api_v1_binding() raises -> PythonObject:
    """The image's typed table (signal/host/native_entry.mojo) as a descriptor capsule."""
    var api = SIGNAL_HOST_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def x_signal_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_signal_call(op, args, context)` on the host column (UNPACK, RUN here with the GIL released, PACK; another
    image's typed table when the call's mode is that image's)."""
    try:
        var job = x_signal_prepare(PythonObject(from_borrowed=args_ptr))
        if len(job.words) > 0:
            if job.run_here:
                var addr = job.words_addr()
                var length = len(job.words)
                try:
                    with GILReleased(Python()):
                        sig_run_host_words(addr, length)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = job
                    raise released_error^
            else:
                x_signal_run_elsewhere(job)
        return x_signal_finish(job^).steal_data()
    except error:
        return x_signal_python_error(error)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_signal_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_signal_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_signal_host")
        m.def_function[entry_numeric_mode]("x_signal_host_numeric_mode")
        m.def_function[entry_host_vendor]("x_signal_host_vendor")
        m.def_function[entry_host_column]("x_signal_host_column")
        m.def_function[entry_flag[X_SIGNAL_HOST_SABOTAGE]]("x_signal_host_sabotage")
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_signal_c, "x_signal_call")
        m.def_function[x_signal_run_binding]("x_signal_run")
        m.def_function[signal_native_api_v1_binding]("signal_native_api_v1")
        m.def_function[entry_numeric_mode]("x_signal_numeric_mode")
        m.def_function[entry_host_vendor]("x_signal_vendor")
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_signal_host: ", e))
