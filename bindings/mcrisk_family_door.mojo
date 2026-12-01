# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The mcrisk family's entry (lane nf-montecarlo, 2026-12-01): `x_mcrisk_call(model, op, args, context)`, registered
by bindings/_mojolearn_mcrisk_host.mojo. Every public function of python/mojolearn/mcrisk.py is one call here; `op` is
the MCRISK_OPN_* word of bindings/mcrisk_opnames.mojo and the door is bindings/mcrisk_native_door.mojo
`mcrisk_operation`. The four-argument shape and the error mapping (`classical_python_error`, which reads the context
at index 3) are the pkpd family's (bindings/pkpd_family_door.mojo). No module state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from bindings.mcrisk_native_door import mcrisk_operation
from bindings.mcrisk_opnames import MCRISK_OPN_BS, MCRISK_OPN_LAST


def x_mcrisk_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_mcrisk_call(model, op, args, context)`: one public Monte Carlo pricing or risk call (UNPACK, RUN, PACK in
    the door)."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: x_mcrisk_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is not b.int or py_type(request[3]) is not b.dict:
            raise Error("TypeError: x_mcrisk_call requires an exact operation word and context dictionary")
        var op = Int(py=request[1])
        if op < MCRISK_OPN_BS or op > MCRISK_OPN_LAST:
            raise Error("RuntimeError: unknown mcrisk operation " + String(op))
        var args = request[2]
        var context = request[3]
        var result = mcrisk_operation(op, args, context)
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
