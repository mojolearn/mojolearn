# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chem family's entry (lane nf-chem, 2026-12-01): `chem_call(op, args, context)`, registered by the family's
host binding (bindings/_mojolearn_chem_host.mojo). Every public function of
python/mojolearn/chem.py is one call here; the operation word picks the door (bindings/chem_door.mojo). No module
state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_IMPORT, ERR_RUNTIME
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.chem_door import (
    chem_read_smiles, chem_morgan, chem_paths, chem_descriptors, chem_descriptor_names, chem_butina, chem_maxmin,
)

#: The operation words of `chem_call(op, args, context)`; bindings/mojolearn/_chem_door.py spells the same numbers.
comptime CHEM_OP_READ_SMILES = 0
comptime CHEM_OP_MORGAN = 1
comptime CHEM_OP_PATHS = 2
comptime CHEM_OP_DESCRIPTORS = 3
comptime CHEM_OP_BUTINA = 4
comptime CHEM_OP_MAXMIN = 5
comptime CHEM_OP_DESCRIPTOR_NAMES = 6


#: The classes this family's errors raise (its ladder before the typed-core conversion: a caller's pending Python error,
#: then these, else ValueError with the text; lane typed-core-L5, bindings/py_error_raise.mojo B3).
comptime _CHEM_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_IMPORT | ERR_RUNTIME


def chem_dispatch(op: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family's dispatch by operation word."""
    if op == CHEM_OP_READ_SMILES:
        return chem_read_smiles(args, context)
    if op == CHEM_OP_MORGAN:
        return chem_morgan(args, context)
    if op == CHEM_OP_PATHS:
        return chem_paths(args, context)
    if op == CHEM_OP_DESCRIPTORS:
        return chem_descriptors(args, context)
    if op == CHEM_OP_BUTINA:
        return chem_butina(args, context)
    if op == CHEM_OP_MAXMIN:
        return chem_maxmin(args, context)
    if op == CHEM_OP_DESCRIPTOR_NAMES:
        return chem_descriptor_names()
    raise Error("RuntimeError: unknown native chem operation " + String(op))


def chem_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`chem_call(op, args, context)`: one public chem operation (UNPACK, RUN, PACK in the callee)."""
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var op = Int(py=call[0])
        var args = call[1]
        var context = call[2]
        classical_connect_numpy(context)
        var result = chem_dispatch(op, args, context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _CHEM_ERRORS)
