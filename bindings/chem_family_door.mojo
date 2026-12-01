# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chem family's entry (lane nf-chem, 2026-12-01): `chem_call(op, args, context)`, registered by the family's
host binding (bindings/chem_binding_host.mojo, to be `_mojolearn_chem_host`). Every public function of
python/mojolearn/chem.py is one call here; the operation word picks the door (bindings/chem_door.mojo). No module
state.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.chem_door import (
    chem_read_smiles, chem_morgan, chem_paths, chem_descriptors, chem_descriptor_names, chem_butina, chem_maxmin,
)

#: The operation words of `chem_call(op, args, context)`; python/mojolearn/_chem_door.py spells the same numbers.
comptime CHEM_OP_READ_SMILES = 0
comptime CHEM_OP_MORGAN = 1
comptime CHEM_OP_PATHS = 2
comptime CHEM_OP_DESCRIPTORS = 3
comptime CHEM_OP_BUTINA = 4
comptime CHEM_OP_MAXMIN = 5
comptime CHEM_OP_DESCRIPTOR_NAMES = 6


def chem_python_error(var error: Error) -> PyObjectPtr:
    """The Python exception of a chem error: the class its text names, once without the prefix (ValueError for a
    text that names none). The same mapping as the survival family's door."""
    if String(error) == PYTHON_ERROR_PENDING:
        return optimizer_python_error(error^)
    if String(error).startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if String(error).startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"), ExceptionType("PyExc_NotImplementedError"))
    if String(error).startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if String(error).startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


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
        return chem_python_error(error^)
