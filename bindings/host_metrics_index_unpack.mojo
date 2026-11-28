# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# UNPACK leaf: the metrics host binding's `_index` (an int argument of a host
# entry), moved whole out of bindings/_mojolearn_metrics_host.mojo by lane
# binding-split-3 (2026-11-28) so the metrics host and the UMAP host binding
# that left it share the one body. The body and its error text are the metrics
# host's, character for character.
from bindings.p3_labels_metrics_native_door import p3_type_word
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call as _balanced_call


def _index(value: PythonObject) raises -> Int:
    # p3-labels-metrics: an exact Python int (every address and size the
    # metric doors pass) is read by PyLong_AsSsize_t; no class-name read,
    # operator module stamp or Python call. A bool is not an exact int and
    # keeps the refusal below; anything else keeps operator.index.
    var small = PythonObject(0)
    if p3_type_word(value._obj_ptr) == p3_type_word(small._obj_ptr):
        return Int(py=value)
    var type_name = String(py=value.__class__.__name__)
    if type_name == "bool" or type_name == "bool_":
        raise Error("metrics host: integers expected, not booleans")
    var operator_module = native_loaded_module("operator")
    # operator.index through the balanced call: PythonObject.__call__ keeps one
    # reference on each argument (bindings/py_balanced.mojo), which leaked every
    # buffer address passed to a host entry.
    return Int(py=_balanced_call(operator_module.index, value))
