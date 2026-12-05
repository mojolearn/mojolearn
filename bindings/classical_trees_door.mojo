# SPDX-License-Identifier: Apache-2.0
# The tree operations (`trees_*`, `host_tree_*`) of
# `classical_native_call`, as their own compiled door (2026-11-07 host split;
# docs/build/HOT_GROUPS.md section 6). bindings/classical_native.mojo
# forwards these operations here with the caller's own argument tuple
# (PyObject_Call of the door table's "trees_native_call", no Python frame), so
# the steps, their order, the contexts they read and the error mapping are
# the ones the classical door ran before: moved unchanged.
from std.python import PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_c_entry import c_entry_args
from bindings.classical_error_boundary_pack import classical_python_error
from bindings.native_operation_codes import operation_table, OP_ROUTE_TREES, OP_ROUTE_HOST_TREE, OP_LEAF_NONE
from bindings.native_operation_names_unpack import operation_lookup, operation_code
from bindings.host_tree_native_door import host_tree_operation
from providers.python.member_gbdt_host_public_door import host_gbdt_public_operation
from bindings.trees_public_native_door import trees_public_operation
from bindings.py_balanced import py_type, py_item
from bindings.admitted_call_door import AdmittedCall
from bindings.classical_door_routes import classical_trees_operation
from bindings.classical_keys_unpack import classical_keys

# TOMBSTONE (lane untangle-loads-2, 2026-12-02): the host saved-model block of the classical table
# (bindings/operation_names_classical.mojo CLASSICAL_TREES_FIRST on: `_trees_leaf` with the KDE and
# IsolationForest host fits, the density constructor/save/digest, `host_bound_hash`, `archive_infer_*`,
# `archive_knn_*`, the `host_infer_*` names and their prefix route in `_trees_prefixed`) moved unchanged to
# bindings/classical_composition_door.mojo `_composition_leaf` (bindings/classical_door_routes.mojo
# `classical_composition_classical_leaf`), so this door, and `_mojolearn_runtime_trees_host`, hold tree code only.
# Code recoverable at 55f7b25ed1.


def _trees_routed(model: PythonObject, route: Int, leaf: Int, name: String, args: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    """A `trees_*` or `host_tree_*` operation of the table, by its route; `name`
    is the table's own String, borrowed (bw2-classical: it was copied per
    call). `leaf` is a `trees_*` name's code (bindings/operation_names_trees.mojo,
    lane bw3-trees), OP_LEAF_NONE for a name the table does not hold."""
    if route == OP_ROUTE_TREES:
        # The public tree ensembles' one-call methods
        # (bindings/trees_public_native.mojo).
        return trees_public_operation(model, leaf, name, args, context)
    if route == OP_ROUTE_HOST_TREE:
        var nk = classical_keys()
        if name == "host_tree_predict" or name == "host_tree_proba" or name == "host_tree_vote":
            # wave 4g / 4h: a HostGBDT's predicts run the Gbdt member and a HostForest's the Forest member
            # (providers/python/member_gbdt_host_public_door.mojo sends them on, after the door's admission
            # `host_tree_prepare`); the door compared the same names after its admission.
            return host_gbdt_public_operation(model, name, args, py_item(context, nk[].k_host_tree_context), context)
        return host_tree_operation(model, name, args, py_item(context, nk[].k_host_tree_context))
    raise Error("TypeError: native operation code is not a tree operation")


def _trees_coded(model: PythonObject, code: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A `trees_*` or `host_tree_*` operation by its integer code."""
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    return _trees_routed(model, table[].routes[code], table[].leaves[code], table[].names[code], args, context)


def _trees_prefixed(model: PythonObject, operation: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A tree-door name the operation table does not hold: the prefixes the
    door forwards by name, in the old order."""
    if operation.startswith("trees_"):
        return _trees_routed(model, OP_ROUTE_TREES, OP_LEAF_NONE, operation, args, context)
    if operation.startswith("host_tree_"):
        return _trees_routed(model, OP_ROUTE_HOST_TREE, OP_LEAF_NONE, operation, args, context)
    raise Error("RuntimeError: unknown native tree operation " + operation)


def classical_trees_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`trees_native_call(model, operation, args, context)`: the same four
    arguments `classical_native_call` received."""
    try:
        var request = c_entry_args(args_ptr, 4, "TypeError: trees_native_call requires model, operation, arguments and context")
        var call = AdmittedCall()
        var b = call.builtins()
        if py_type(request[1]) is b.int and py_type(request[3]) is b.dict:
            var coded = _trees_coded(request[0], Int(py=request[1]), request[2], request[3])
            return coded.steal_data()
        if py_type(request[1]) is not b.str or py_type(request[3]) is not b.dict:
            raise Error("TypeError: native classical operations require an exact operation string and context dictionary")
        # bw2-classical: one dictionary lookup of the caller's own str in the
        # operation table (it was copied into a String and walked through the
        # door's 23 name and prefix tests twice, here and in the route test).
        # Only a name the table does not hold builds its String.
        var names = operation_lookup()
        var code = operation_code(names, request[1])
        if code >= 0:
            var route = names[].table.routes[code]
            if route == OP_ROUTE_TREES or route == OP_ROUTE_HOST_TREE:
                var routed = _trees_routed(request[0], route, names[].table.leaves[code], names[].table.names[code],
                                           request[2], request[3])
                return routed.steal_data()
            raise Error("RuntimeError: unknown native tree operation " + String(request[1]))
        var operation = String(request[1])
        if not classical_trees_operation(operation):
            raise Error("RuntimeError: unknown native tree operation " + operation)
        var result = _trees_prefixed(request[0], operation, request[2], request[3])
        return result.steal_data()
    except error:
        return classical_python_error(error^, args_ptr)
