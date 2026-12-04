# SPDX-License-Identifier: Apache-2.0
"""UNPACK's typed operand: an `ArrayDesc` (core/array_desc.mojo) and the Python owner that pins its words (lane
typed-core-pilot, 2026-12-04; docs/plans/TYPED_CORE.md "The shared blocks", B2).

The owner is moved in (no reference count change per call). RUN takes `pinned.desc` by borrow; the door keeps
`pinned` named until RUN's buffers are packed (the owner pin), and hands `pinned.owner` only to the transport call
that still takes the x_prep record (`xprep_run_caps`).

    pinned_xprep(values)   the x_prep record `(kind, buffer, indices, rows, cols)` of `xprep_values` as a record
                           operand: the two shape reads the doors made, nothing else
    pinned_dense_f32(value, address, rows, cols)
                           a C-order float32 block whose address UNPACK already read
"""
from std.python import PythonObject
from core.array_desc import ArrayDesc, array_desc_c_f32, array_desc_record_f32, ARRAY_FINITE_UNKNOWN


struct PinnedArray(Movable):
    """The descriptor RUN reads and the Python object that owns its words."""
    var desc: ArrayDesc
    var owner: PythonObject

    def __init__(out self, desc: ArrayDesc, var owner: PythonObject):
        self.desc = desc
        self.owner = owner^


def pinned_xprep(var values: PythonObject) raises -> PinnedArray:
    """An x_prep record `(kind, buffer, indices, rows, cols)` (bindings/x_prep_native_owner_door.mojo
    `xprep_values`): its rows and columns read once (the two `Int(py=values[3])`, `Int(py=values[4])` reads every
    x_prep door made), the record itself as the owner pin."""
    var desc = array_desc_record_f32(Int(py=values[3]), Int(py=values[4]))
    return PinnedArray(desc, values^)


def pinned_dense_f32(var value: PythonObject, address: Int, rows: Int, cols: Int) -> PinnedArray:
    """A C-order float32 rows x cols block at `address` (read by the caller), pinned by `value`."""
    return PinnedArray(array_desc_c_f32(address, rows, cols, ARRAY_FINITE_UNKNOWN), value^)
