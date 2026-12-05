# SPDX-License-Identifier: Apache-2.0
"""X of one public Prep operation as member views (moved from providers/python/prep_public_member_door.mojo, lane
typed-core-L8 wave 4e, the ask of lanes 4 and 6): a LEAF. It imports X's admission (`xprep_values`), the array
address read and the member ABI's matrix type only: no prep door, no public adapter, no member boundary, so every
public Prep door may import it without a cycle. providers/python/prep_public_member_door.mojo re-exports both names.

SERIAL BY NATURE: one public operation's UNPACK of X.
"""
from std.python import PythonObject
from bindings.classical_arrays_door import classical_address
from bindings.x_prep_native_owner_door import xprep_values
from core.member_abi import MemberMatrix, MEMBER_I64


struct PrepPublicX(Movable):
    """X of one public operation as member views: `record` is the door's x_prep record (it owns X's admitted
    words: keep it named past the RUN), `x` the whole X (a fold's base), `row_index` a fold's int64 row numbers
    (rows 0: X is whole), `rows` x `cols` the rows the operation reads."""
    var record: PythonObject
    var x: MemberMatrix
    var row_index: MemberMatrix
    var rows: Int
    var cols: Int

    def __init__(out self, var record: PythonObject, x: MemberMatrix, row_index: MemberMatrix, rows: Int, cols: Int):
        self.record = record^
        self.x = x
        self.row_index = row_index
        self.rows = rows
        self.cols = cols


def prep_public_x(source: PythonObject, entries: PythonObject, run: PythonObject) raises -> PrepPublicX:
    """UNPACK: X through the door's admission (`xprep_values`, unchanged: the same conversion, refusals and the
    DeviceRows device test). A fold kept on the device (record kind 1) is handed as its whole base and its int64
    row numbers (MEMBER_CAN_ROW_INDEX: the member gathers it on the device where the door's transport did)."""
    var record = xprep_values(source, entries, run)
    var rows = Int(py=record[3])
    var cols = Int(py=record[4])
    var base = record[1]
    var address = Int(py=classical_address(base))
    var index = MemberMatrix()
    var whole = rows
    if Int(py=record[0]) == 1:
        var indices = record[2]
        index = MemberMatrix(Int(py=classical_address(indices)), rows, 1, MEMBER_I64)
        _ = indices  # the record keeps the row numbers alive
        whole = Int(py=base.shape[0])
    var out = PrepPublicX(record^, MemberMatrix(address, whole, cols), index, rows, cols)
    _ = base  # named after the result takes the address; the record (in the result) keeps X's words alive
    return out^
