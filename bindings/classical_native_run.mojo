# SPDX-License-Identifier: Apache-2.0
# RUN part of bindings/classical_native.mojo: typed Mojo only (no Python
# imports); the door in classical_native.mojo keeps the unpack and pack.
from bindings.native_operation_codes import (
    operation_table, OP_ROUTE_TREES, OP_ROUTE_HOST_TREE, OP_ROUTE_CLASSICAL,
    family_route_owner, family_owner_door,
    FAMILY_DOOR_CLUSTER, FAMILY_DOOR_METRICS, FAMILY_DOOR_LINALG, FAMILY_DOOR_PARALLEL,
)
from bindings.classical_door_routes import classical_composition_trees_leaf

#: The door a coded operation is forwarded to (`classical_coded_door`).
comptime CLASSICAL_DOOR_FAMILY = 0
comptime CLASSICAL_DOOR_TREES = 1
comptime CLASSICAL_DOOR_COMPOSITION = 2
#: The family doors other than the kernel one (lane family-host-split-1,
#: 2026-11-28): CLASSICAL_DOOR_COMPOSITION plus the owner's `FAMILY_DOOR_*`
#: (bindings/native_operation_codes.mojo `family_owner_door`).
#: CLASSICAL_DOOR_FAMILY stays the kernel door (`family_native_call`).
comptime CLASSICAL_DOOR_CLUSTER = 3
comptime CLASSICAL_DOOR_METRICS = 4
comptime CLASSICAL_DOOR_LINALG = 5
comptime CLASSICAL_DOOR_PARALLEL = 6


def classical_coded_door(code: Int) raises -> Int:
    """The door of the operation with this integer code: the composition
    door's (a `trees_*` leaf of the estimators that hold any member, lane
    host-split-1), the tree door's, else the door of the family owner's
    release family (lane family-host-split-1). One table read, as
    `classical_coded_trees` made, plus the leaf read and its range tests for
    a tree route, or the family route word's read and the owner compares of
    `family_owner_door` for a family route."""
    comptime assert CLASSICAL_DOOR_CLUSTER == CLASSICAL_DOOR_COMPOSITION + FAMILY_DOOR_CLUSTER, "classical doors: the family doors follow the composition door"
    comptime assert CLASSICAL_DOOR_METRICS == CLASSICAL_DOOR_COMPOSITION + FAMILY_DOOR_METRICS, "classical doors: the family doors follow the composition door"
    comptime assert CLASSICAL_DOOR_LINALG == CLASSICAL_DOOR_COMPOSITION + FAMILY_DOOR_LINALG, "classical doors: the family doors follow the composition door"
    comptime assert CLASSICAL_DOOR_PARALLEL == CLASSICAL_DOOR_COMPOSITION + FAMILY_DOOR_PARALLEL, "classical doors: the family doors follow the composition door"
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
    var family = family_owner_door(family_route_owner(table[].family_routes[code]))
    if family >= FAMILY_DOOR_CLUSTER:
        return CLASSICAL_DOOR_COMPOSITION + family
    return CLASSICAL_DOOR_FAMILY
