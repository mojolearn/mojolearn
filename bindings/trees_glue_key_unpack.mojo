# SPDX-License-Identifier: Apache-2.0
# The x_trees glue entry a connected trees table names (wave 6 lane L3e), moved unchanged out of
# bindings/trees_explainer_native_door.mojo by lane SCR (wave 6) so the forest auxiliary door
# (bindings/trees_public_auxiliary_door.mojo) reaches the same entry without importing the explainer door: one copy
# for TreeExplainer, ImportedTreeModel (bindings/trees_import_door.mojo) and the forests' apply / staged_predict /
# predict_with_leaves / RandomTreesEmbedding.apply. Metadata reads once per call or construction; no loop.
from std.python import Python, PythonObject
from bindings.py_balanced import py_get
from core.entry_table import EntryRef, entry_ref_word
from core.native_descriptor_abi import NativeDescriptorCall
from core.trees_entry_table import TreesEntryKey
from xtrees.glue_abi import XT_OP_COUNT
from xtrees.glue_calls import xt_ref


def trees_glue_key(table: PythonObject) raises -> PythonObject:
    """The x_trees glue key of a connected table, read once by a constructor: `(mode, vendor)`
    (`x_trees_native_key`), or on a build with no vendor word `(mode, -1, entry address)` (the bridge's
    `x_trees_glue_unkeyed_key`, xtrees/glue_runs.mojo `XTreesGlueUnkeyed`; wave 6 lane L3e), or None."""
    var key = py_get(table, PythonObject("x_trees_native_key"))
    if key is not None:
        return key
    var unkeyed = py_get(table, PythonObject("x_trees_glue_unkeyed_key"))
    if unkeyed is None:
        return unkeyed
    return Python.tuple(unkeyed[0], PythonObject(-1), unkeyed[1])


def trees_glue_ref(key: PythonObject) raises -> EntryRef:
    """The glue entry a `trees_glue_key` names: the trees table's (resolved once), or the unkeyed image's own."""
    if len(key) == 3:
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=Int(py=key[2]))[0]
        return EntryRef(call, entry_ref_word(Int(py=key[0]), 0xFF, XT_OP_COUNT))
    return xt_ref(TreesEntryKey(Int(py=key[0]), Int(py=key[1])))
