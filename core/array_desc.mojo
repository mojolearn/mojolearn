# SPDX-License-Identifier: Apache-2.0
"""The typed array descriptor RUN receives from UNPACK (lane typed-core-pilot, 2026-12-04;
docs/plans/TYPED_CORE.md "The shared blocks", B2).

UNPACK turns a caller's array into an `ArrayDesc`: where the words are, their shape and element strides, their dtype
and what admission already knows about their finiteness. The Python object that owns the words (the owner pin) stays
in the UNPACK record beside the descriptor (bindings/py_array_desc.mojo `PinnedArray`): this file imports no Python,
so a RUN module takes an `ArrayDesc` by borrow and never names a Python type (tools/python_free_dirs.sh).

    ArrayDesc(address, rows, cols, s0, s1, dtype, finite)
        address  the first word's address; ARRAY_ADDR_RECORD (0) for an operand the x_prep transport reads through
                 its own record (a resident row selection, a host snapshot): RUN then carries the shape only
        rows, cols  rows x cols; a vector is rows x 1
        s0, s1   element strides (not byte strides) of a row and a column; C order is (cols, 1)
        dtype    ARRAY_F32, ARRAY_F64, ARRAY_I32, ARRAY_I64, ARRAY_U8
        finite   ARRAY_FINITE_UNKNOWN (no scan ran), ARRAY_FINITE_YES, ARRAY_FINITE_NO

Building a descriptor reads nothing and allocates nothing: the fields are words UNPACK already read once per call.
"""

comptime ARRAY_F32 = 0
comptime ARRAY_F64 = 1
comptime ARRAY_I32 = 2
comptime ARRAY_I64 = 3
comptime ARRAY_U8 = 4

comptime ARRAY_FINITE_UNKNOWN = 0
comptime ARRAY_FINITE_YES = 1
comptime ARRAY_FINITE_NO = 2

#: The address word of an operand the transport reads through its own record.
comptime ARRAY_ADDR_RECORD = 0


@fieldwise_init
struct ArrayDesc(ImplicitlyCopyable, Movable):
    """One admitted operand as typed words (see the module docstring). Eight Int words: copied by value."""
    var address: Int
    var rows: Int
    var cols: Int
    var s0: Int
    var s1: Int
    var dtype: Int
    var finite: Int

    def words(self) -> Int:
        """rows * cols."""
        return self.rows * self.cols

    def is_record(self) -> Bool:
        """True when the transport reads the words through its own record (no address here)."""
        return self.address == ARRAY_ADDR_RECORD


@always_inline
def array_desc_c_f32(address: Int, rows: Int, cols: Int, finite: Int) -> ArrayDesc:
    """A C-order float32 rows x cols block at `address`."""
    return ArrayDesc(address, rows, cols, cols, 1, ARRAY_F32, finite)


@always_inline
def array_desc_record_f32(rows: Int, cols: Int) -> ArrayDesc:
    """A float32 rows x cols operand the x_prep transport reads through its record (finiteness not scanned)."""
    return ArrayDesc(ARRAY_ADDR_RECORD, rows, cols, cols, 1, ARRAY_F32, ARRAY_FINITE_UNKNOWN)
