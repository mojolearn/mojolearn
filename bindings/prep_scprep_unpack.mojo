# SPDX-License-Identifier: Apache-2.0
"""The count-data transformers' scalar UNPACK reads (lane pyout-w6-L6c): `_repr` and `_float` moved unchanged from
the count-data door (bindings/prep_scprep_native_door.mojo, which imports them back) so that a public adapter over the
Prep member reads a fitted scalar where and as the door read it (TotalCountNormalizer's `target_sum_`, after its
`excluded_` check), without a module cycle. A leaf: it imports no preprocessing door. `b` is the builtins module the
public call admitted once (the door's), passed by reference.

SERIAL BY NATURE: one parameter read per public call.
"""
from std.python import PythonObject
from bindings.py_balanced import py_call, py_type


def _repr(value: PythonObject, b: PythonObject) raises -> String:
    return String(py_call(b.repr, value))


def _float(value: PythonObject, what: String, b: PythonObject) raises -> Float64:
    if py_type(value) is b.bool or py_type(value) is b.str:
        raise Error("TypeError: " + what + " must be a real number, got " + _repr(value, b))
    return Float64(py=py_call(b.float, value))
