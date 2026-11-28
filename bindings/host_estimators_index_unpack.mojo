# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# UNPACK leaf: the estimators host binding's `_index` (an int argument of a host
# entry), moved whole out of bindings/_mojolearn_estimators_host.mojo by lane
# binding-split-2 (2026-11-28) so the estimators host and the decomp and density
# host bindings that left it share the one body. The body and its error text are
# the estimators host's, character for character.
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call as _balanced_call
from bindings.py_balanced import py_type as _balanced_type


def _index(value: PythonObject) raises -> Int:
    # Exact Python int (every buffer address and size the owners pass): one
    # type-pointer compare and a native integer read; no class-name strings,
    # module lookup or operator.index call. bool is its own class, so it
    # never takes this path. Anything else keeps the full admission below.
    if _balanced_type(value) is _balanced_type(PythonObject(0)):
        return Int(py=value)
    var type_name = String(py=value.__class__.__name__)
    if type_name == "bool" or type_name == "bool_":
        raise Error("estimators host: integers expected, not booleans")
    var operator_module = native_loaded_module("operator")
    # operator.index through the balanced call: PythonObject.__call__ keeps one
    # reference on each argument (bindings/py_balanced.mojo), which leaked every
    # buffer address passed to a host entry.
    return Int(py=_balanced_call(operator_module.index, value))
