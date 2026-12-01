# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The drug-development family's entry (lane nf-pharmadev, 2026-12-01): `x_pharmadev_call(model, op, args, context)`,
registered by bindings/_mojolearn_pharmadev_host.mojo. Every public function of python/mojolearn/pharmadev.py is one
call here; `op` is the PD_OPN_* word of bindings/pharmadev_operation_names.mojo and the door is
bindings/pharmadev_native_door.mojo `pharmadev_operation`. The four-argument shape and the error mapping
(`classical_python_error`, which reads the context at index 3) are the pkpd family's entry's
(bindings/pkpd_family_door.mojo). No module state."""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.py_balanced import py_type
from bindings.admitted_call_door import AdmittedCall
from bindings.pharmadev_native_door import pharmadev_operation
from bindings.pharmadev_operation_names import PD_OPN_NCA, PD_OPN_LAST


def x_pharmadev_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`x_pharmadev_call(model, op, args, context)`: one public drug-development call (UNPACK, RUN, PACK in the
    door)."""
    try:
        var request = PythonObject(from_borrowed=args_ptr)
        if len(request) != 4:
            raise Error("TypeError: x_pharmadev_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is not b.int or py_type(request[3]) is not b.dict:
            raise Error("TypeError: x_pharmadev_call requires an exact operation word and context dictionary")
        var op = Int(py=request[1])
        if op < PD_OPN_NCA or op > PD_OPN_LAST:
            raise Error("RuntimeError: unknown drug-development operation " + String(op))
        var args = request[2]
        var context = request[3]
        var result = pharmadev_operation(op, args, context)
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
