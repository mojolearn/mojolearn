# SPDX-License-Identifier: Apache-2.0
# RUN part of bindings/classical_native.mojo: typed Mojo only (no Python
# imports); the door in classical_native.mojo keeps the unpack and pack.
from bindings.native_operation_codes import operation_table, OP_ROUTE_TREES, OP_ROUTE_HOST_TREE, OP_ROUTE_CLASSICAL
from bindings.classical_door_routes import classical_composition_trees_leaf

#: The door a coded operation is forwarded to (`classical_coded_door`).
comptime CLASSICAL_DOOR_FAMILY = 0
comptime CLASSICAL_DOOR_TREES = 1
comptime CLASSICAL_DOOR_COMPOSITION = 2


def classical_coded_door(code: Int) raises -> Int:
    """The door of the operation with this integer code: the composition
    door's (a `trees_*` leaf of the estimators that hold any member, lane
    host-split-1), the tree door's, else the family door's. One table read,
    as `classical_coded_trees` made, plus the leaf read and its range tests
    for a tree route."""
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    var route = table[].routes[code]
    if route == OP_ROUTE_CLASSICAL:
        # The classical door's own names are string operations only
        # (`operation_code_names` never hands their codes to Python).
        raise Error("TypeError: unknown native operation code")
    if route == OP_ROUTE_TREES:
        if classical_composition_trees_leaf(table[].leaves[code]):
            return CLASSICAL_DOOR_COMPOSITION
        return CLASSICAL_DOOR_TREES
    if route == OP_ROUTE_HOST_TREE:
        return CLASSICAL_DOOR_TREES
    return CLASSICAL_DOOR_FAMILY
