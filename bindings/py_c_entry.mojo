# SPDX-License-Identifier: Apache-2.0
"""The C-ABI entry's argument step, written once (lane typed-core-L8, 2026-12-04; docs/plans/TYPED_CORE.md "The shared
blocks", B10).

A `def <name>_c(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr` entry borrows its argument tuple and
checks its arity before UNPACK. 486 doors wrote those three lines out:

    var args = PythonObject(from_borrowed=packed)
    if len(args) != 3:
        raise Error("TypeError: ops_session_call expects three arguments")

`var args = c_entry_args(packed, 3, "TypeError: ops_session_call expects three arguments")` is the same borrow, the
same length read and the same refusal text (a `StaticString` made an `Error` on the raise path only). The entry keeps
its own `try`/`except` and its own error ladder (B3 `bindings/py_error_raise.mojo`, or the family's reporter): the C
entry itself stays a plain function, so tools/mojo_registrations.py reads `def_py_c_function(<name>_c, "<name>")`
as before.
"""
from std.python import PythonObject
from std.python._cpython import PyObjectPtr


@always_inline
def c_entry_args(packed: PyObjectPtr, arity: Int, words: StaticString) raises -> PythonObject:
    """The borrowed argument tuple of a C entry, refused with `words` unless it holds `arity` items."""
    var args = PythonObject(from_borrowed=packed)
    if len(args) != arity:
        raise Error(words)
    return args^
