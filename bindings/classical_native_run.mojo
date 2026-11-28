# SPDX-License-Identifier: Apache-2.0
# RUN part of bindings/classical_native.mojo: typed Mojo only (no Python
# imports); the door in classical_native.mojo keeps the unpack and pack.
from bindings.native_operation_codes import operation_table
from bindings.operation_names_classical import (
    CLASSICAL_LEAF_TREES_DOOR, CLASSICAL_LEAF_FAMILY_DOOR, CLASSICAL_LEAF_COMPOSITION_DOOR,
)

#: The door a coded operation is forwarded to (`classical_coded_door`): the
#: words the operation table stores in its `doors` column.
comptime CLASSICAL_DOOR_FAMILY = CLASSICAL_LEAF_FAMILY_DOOR
comptime CLASSICAL_DOOR_TREES = CLASSICAL_LEAF_TREES_DOOR
comptime CLASSICAL_DOOR_COMPOSITION = CLASSICAL_LEAF_COMPOSITION_DOOR


def classical_coded_door(code: Int) raises -> Int:
    """The door of the operation with this integer code: the composition
    door's (a `trees_*` leaf of the estimators that hold any member, lane
    host-split-1), the tree door's, else the family door's. ONE read of the
    table's `doors` column, decided when the table was built
    (bindings/native_operation_codes.mojo `OperationTable`; lane
    composition-state-1): no route chain and no leaf range test per call."""
    comptime assert CLASSICAL_LEAF_TREES_DOOR == -2 and CLASSICAL_LEAF_FAMILY_DOOR == -3 and CLASSICAL_LEAF_COMPOSITION_DOOR == -4, (
        "classical doors: the three coded doors are the contiguous words -4 .. -2"
    )
    var table = operation_table()
    if code < 0 or code >= len(table[].names):
        raise Error("TypeError: unknown native operation code")
    var door = table[].doors[code]
    if door > CLASSICAL_LEAF_TREES_DOOR or door < CLASSICAL_LEAF_COMPOSITION_DOOR:
        # The classical door's own names (a leaf of its own, the archive
        # readers' word included) are string operations only
        # (`operation_code_names` never hands their codes to Python).
        raise Error("TypeError: unknown native operation code")
    return door
