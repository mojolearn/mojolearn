# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pkpd family's entry (lane audit-build, 2026-11-29): `x_pkpd_call(model, op, args, context)`, registered by
bindings/_mojolearn_pkpd_host.mojo. Every public function of python/mojolearn/_pmx_numerics.py (expm, expm_multiply,
simulate) is one call here; `op` is the PKPD_OPN_* word of bindings/operation_names_pkpd.mojo and the door is
bindings/pkpd_native_door.mojo `pkpd_operation`, unchanged. Until this lane these were the `family_pk_*` names of
the shared operation table, served by the linalg owner door (bindings/classical_linalg_door.mojo), which the shared
parallel host compiles too: a pkpd edit rebuilt the shared core and so re-recorded every family. The four-argument
shape is the one the linalg door received, so the error mapping (`classical_python_error`, which reads the context
at index 3) is the one it ran. No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from bindings.pkpd_native_door import pkpd_operation
from bindings.operation_names_pkpd import PKPD_OPN_FAMILY_PK_EXPM, PKPD_OPN_FAMILY_PK_SIMULATE


def x_pkpd_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_pkpd_call(model, op, args, context)`: one public pharmacometrics numerics call (UNPACK, RUN, PACK in the
    door)."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: x_pkpd_call requires model, operation, arguments and context")
        # the linalg door's admission of the same four arguments: an exact int word and a context dictionary
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is not b.int or py_type(request[3]) is not b.dict:
            raise Error("TypeError: x_pkpd_call requires an exact operation word and context dictionary")
        var op = Int(py=request[1])
        if op < PKPD_OPN_FAMILY_PK_EXPM or op > PKPD_OPN_FAMILY_PK_SIMULATE:
            raise Error("RuntimeError: unknown pharmacometrics operation " + String(op))
        var args = request[2]
        var context = request[3]
        var result = pkpd_operation(op, args, context)
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
