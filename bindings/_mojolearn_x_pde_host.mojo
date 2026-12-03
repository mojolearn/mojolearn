# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for `_mojolearn_x_pde` (`mojolearn.pde`, lane nf-pde, 2026-12-01; release family pde). HOST ONLY:
no DeviceContext, no kernel launch. Lands as bindings/_mojolearn_x_pde_host.mojo (pde/REGISTRATION.md).

The GPU binding's export names and contract: `x_pde_call` is the same door (bindings/pde_door.mojo), `x_pde_run`
runs the host column (pde/host/pde_host.mojo: the same bodies, split across the host's cores). It routes
`_mojolearn_x_pde` on a CPU-only install and serves device="cpu" beside a GPU set. The sabotage arm
(-D MOJOLEARN_HOST_SABOTAGE=1) is pde/host/pde_host.mojo `PDE_HOST_SABOTAGE`.

Module state: none of this family's own. The spectral solvers call the FFT family's host pass, whose kept tables
are that family's process store (x_fft/host/fft_host.mojo `_HOST_TABLES`, a SharedSlot found by name with its
layout word): this image and `_mojolearn_x_fft_host` compile the same source, so both copies read one store of one
layout, under its lock.
"""
from core.experiment_guards_base import BASE_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased, PyObjectPtr
from std.python.bindings import PythonModuleBuilder
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE
from bindings.pde_door import x_pde_prepare, x_pde_finish, x_pde_python_error, x_pde_run_elsewhere
from bindings.admitted_input_unpack import register_admitted_buffer_pin, AdmittedBufferPin
from bindings.admitted_buffer_pin_owner_unpack import admitted_buffer_pin_pins
from bindings.native_owner_registry_unpack import register_native_owner_type
from pde.pde_plan import pde_request_read
from pde.host.pde_host import pde_run_host, PDE_HOST_SABOTAGE


def x_pde_run_binding(words: PythonObject, count: PythonObject) raises -> PythonObject:
    """RUN on the host column: the request of `count` Int64 words at address `words`; None, or the error's text."""
    var address = Int(py=words)
    var n = Int(py=count)
    var failure = String("")
    with GILReleased(Python()):
        try:
            pde_run_host(pde_request_read(address, n))
        except error:
            failure = String(error)
    if failure != "":
        return PythonObject(failure)
    return PythonObject(None)


def x_pde_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_pde_call(op, args, context)` on the host column: UNPACK, RUN here with the GIL released (or in the image
    the call's mode selects), PACK."""
    try:
        var job = x_pde_prepare(PythonObject(from_borrowed=args_ptr))
        if job.run_here:
            var request = pde_request_read(job.words_addr(), len(job.words))
            with GILReleased(Python()):
                pde_run_host(request)
        else:
            x_pde_run_elsewhere(job)
        return x_pde_finish(job^).steal_data()
    except error:
        return x_pde_python_error(error)


def x_pde_host_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def x_pde_host_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


def x_pde_host_column_binding() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "x_pde host: pass -D MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def x_pde_host_sabotage_binding() raises -> PythonObject:
    return PythonObject(PDE_HOST_SABOTAGE)


def x_pde_numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def x_pde_vendor_binding() raises -> PythonObject:
    return PythonObject(String("cpu"))


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_pde_host.mojo (the per-binding
# build, the per-binding build (`tools/merged_bindings.py entry`)) and in the merged roots tools/merged_bindings.py writes from
# bindings/merged_groups.json.
def build__mojolearn_x_pde_host() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_pde_host")
        m.def_function[x_pde_host_numeric_mode_binding]("x_pde_host_numeric_mode")
        m.def_function[x_pde_host_vendor_binding]("x_pde_host_vendor")
        m.def_function[x_pde_host_column_binding]("x_pde_host_column")
        m.def_function[x_pde_host_sabotage_binding]("x_pde_host_sabotage")
        # the borrowed-buffer pin type the door allocates for a foreign exporter (a NumPy input), once per process
        # (bindings/admitted_input_unpack.mojo `register_admitted_buffer_pin`)
        register_admitted_buffer_pin(m)
        m.def_py_c_function(x_pde_c, "x_pde_call")
        m.def_function[x_pde_run_binding]("x_pde_run")
        m.def_function[x_pde_numeric_mode_binding]("x_pde_numeric_mode")
        m.def_function[x_pde_vendor_binding]("x_pde_vendor")
        var published = m.finalize()
        register_native_owner_type[AdmittedBufferPin[]](published, admitted_buffer_pin_pins)
        return published
    except e:
        abort(String("failed to create _mojolearn_x_pde_host: ", e))
