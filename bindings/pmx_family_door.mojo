# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pharmacometrics diagnostics' entry (lane audit-build, 2026-11-29): `x_pmx_call(model, op, args, context)`,
registered by bindings/_mojolearn_x_pmx_host.mojo (release family nlme). Every public diagnostic of
python/mojolearn/pharmacometrics.py (vpc, npde) is one call here; `op` is a PMX_CALL_* word below and the door is
bindings/linalg_ops_pmx_door.mojo `pm_operation`, unchanged. Until this lane these were the `family_pm_*` names of
the shared operation table, served by the linalg owner door, which the shared parallel host compiles too: an edit to
the door or to pmx/words.mojo rebuilt the shared core and so re-recorded every family. The four-argument shape and
the error mapping are the linalg door's. No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from bindings.linalg_ops_pmx_door import pm_operation, PMX_CALL_VPC, PMX_CALL_NPDE


def x_pmx_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_pmx_call(model, op, args, context)`: one public pharmacometrics diagnostic (UNPACK, RUN, PACK in the door)."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: x_pmx_call requires model, operation, arguments and context")
        # the linalg door's admission of the same four arguments: an exact int word and a context dictionary
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is not b.int or py_type(request[3]) is not b.dict:
            raise Error("TypeError: x_pmx_call requires an exact operation word and context dictionary")
        var op = Int(py=request[1])
        if op != PMX_CALL_VPC and op != PMX_CALL_NPDE:
            raise Error("RuntimeError: unknown pharmacometrics operation " + String(op))
        var args = request[2]
        var context = request[3]
        var result = pm_operation(op, args^, context)
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
