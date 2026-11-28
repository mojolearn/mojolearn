# SPDX-License-Identifier: Apache-2.0
# RUN part of bindings/classical_native.mojo: typed Mojo only (no Python
# imports); the door in classical_native.mojo keeps the unpack and pack.
from bindings.native_operation_codes import (
    operation_table, OP_DOOR_NONE, OP_DOOR_TREES, OP_DOOR_FAMILY, OP_DOOR_COMPOSITION, OP_DOOR_CLUSTER,
)

#: The door a coded operation is forwarded to (`classical_coded_door`): the
#: `OP_DOOR_*` words of the operation table's `doors` column
#: (bindings/native_operation_codes.mojo), resolved once per process at table
#: fill. The family doors after the kernel one (lane family-host-split-1,
#: 2026-11-28) are CLASSICAL_DOOR_CLUSTER and above.
comptime CLASSICAL_DOOR_TREES = 0
comptime CLASSICAL_DOOR_FAMILY = 1
comptime CLASSICAL_DOOR_COMPOSITION = 2
comptime CLASSICAL_DOOR_CLUSTER = 3


def classical_coded_door(code: Int) raises -> Int:
    """The door of the operation with this integer code: ONE read of the
    table's `doors` column and one compare. (`classical_coded_trees` read the
    route and made up to three compares; lane host-split-1 added the leaf
    read and its range tests for a tree route. Both are done once per
    process now, at table fill.)"""
    comptime assert CLASSICAL_DOOR_TREES == OP_DOOR_TREES, "classical doors are the table's OP_DOOR_* words"
    comptime assert CLASSICAL_DOOR_FAMILY == OP_DOOR_FAMILY, "classical doors are the table's OP_DOOR_* words"
    comptime assert CLASSICAL_DOOR_COMPOSITION == OP_DOOR_COMPOSITION, "classical doors are the table's OP_DOOR_* words"
    comptime assert CLASSICAL_DOOR_CLUSTER == OP_DOOR_CLUSTER, "classical doors are the table's OP_DOOR_* words"
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    var door = table[].doors[code]
    if door == OP_DOOR_NONE:
        # The classical door's own names are string operations only
        # (`operation_code_names` never hands their codes to Python).
        raise Error("TypeError: unknown native operation code")
    return door
