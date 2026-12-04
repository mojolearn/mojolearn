# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# UNPACK leaf: the svm host binding's `_index` (an int argument of a host
# entry), moved whole out of bindings/_mojolearn_svm_host.mojo by lane
# binding-split-1 (2026-11-28) so the svm host and the iforest host binding
# that left it share the one body. The body and its error text are the svm
# host's, character for character.
from std.python import PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call as _balanced_call, py_type as _svm_host_type


def _index(value: PythonObject) raises -> Int:
    # An exact int (every address and count the owners pass) is read
    # directly (lane p3-svm-gp-kernel, row 469): no class-name build, module
    # lookup or operator.index call. Anything else keeps the full path.
    if _svm_host_type(value) is builtin_types()[].t_int:
        return Int(py=value)
    var type_name = String(py=value.__class__.__name__)
    if type_name == "bool" or type_name == "bool_":
        raise Error("svm host: integers expected, not booleans")
    var operator_module = native_loaded_module("operator")
    # operator.index through the balanced call: PythonObject.__call__ keeps one
    # reference on each argument (bindings/py_balanced.mojo), which leaked every
    # buffer address passed to a host entry.
    return Int(py=_balanced_call(operator_module.index, value))
