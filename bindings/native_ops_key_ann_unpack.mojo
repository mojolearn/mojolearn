# SPDX-License-Identifier: Apache-2.0
"""UNPACK of the table keys the ANN, TSNE and PCA-start owners need (lane
calltable-cn-ann, 2026-11-11): the `(mode, vendor)` an image recorded as its
module attribute when it published its table. One exact dictionary read of
the module's `__dict__` per call; the entries are then called natively
(core/neighbors_entry_table_ann.mojo, core/decomp_entry_table_pca.mojo).
Vendor 0 is the CPU column."""
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_type, py_get, py_fields
from bindings.py_scalars import builtin_types
from core.neighbors_entry_table import NeighborsEntryKey


def _module_key(binding: PythonObject, attribute: String, what: String) raises -> NeighborsEntryKey:
    var b = native_loaded_module("builtins")
    if py_type(binding) is not py_type(b):
        raise Error("TypeError: " + what + " execution requires its connected native module")
    var key = py_get(py_fields(binding), attribute)
    if (key is None or py_type(key) is not b.tuple or len(key) != 2
            or py_type(key[0]) is not b.int or py_type(key[1]) is not b.int):
        raise Error("ImportError: mojolearn: the " + what + " binding publishes no native " + attribute
                    + " table key; rebuild it")
    return NeighborsEntryKey(Int(py=key[0]), Int(py=key[1]))


def ann_ops_key(binding: PythonObject) raises -> NeighborsEntryKey:
    """The ANN operations table key of `_mojolearn_x_ann` /
    `_mojolearn_x_ann_host` (`x_ann_native_key`)."""
    return _module_key(binding, "x_ann_native_key", "x_ann")


def ann_function_ops_words(binding: PythonObject) raises -> Tuple[NeighborsEntryKey, Int]:
    """`ann_ops_key`, for refine / knn_graph (lane typed-core-L8 wave 5b): (the key, 0), the same reads as before;
    or, only when that read refuses a connected module recording no key and the module records
    `x_ann_unkeyed_entry` (a GPU image built with no vendor, bindings/_mojolearn_x_ann.mojo `_publish_ann_ops`),
    (a key nothing reads, the address of that image-lifetime entry). Any other refusal is raised unchanged."""
    try:
        return (ann_ops_key(binding), 0)
    except error:
        if not String(error).startswith("ImportError"):
            raise error^
        var unkeyed = py_get(py_fields(binding), "x_ann_unkeyed_entry")
        if unkeyed is None or py_type(unkeyed) is not builtin_types()[].t_int:
            raise error^
        return (NeighborsEntryKey(0, -1), Int(py=unkeyed))


def decomp_pca_ops_key(binding: PythonObject) raises -> NeighborsEntryKey:
    """The PCA owned-fit table key of `_mojolearn_decomp` /
    `_mojolearn_decomp_host` (`decomp_pca_native_key`; the estimators
    binding's until lane binding-split-2)."""
    return _module_key(binding, "decomp_pca_native_key", "decomp")
