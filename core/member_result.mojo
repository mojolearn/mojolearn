# SPDX-License-Identifier: Apache-2.0
"""THE DATA-SIZED OUTPUTS OF ONE CALL (lane R1 READER-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6 "ragged
outputs", 4.2 "RESULT handles"). Python-free.

`MemberResult` holds the arrays whose sizes are known only after a call (radius_neighbors' distances and indices, a
data-sized function output), copied ONCE into storage the core owns, so the state (or the inputs) may change
afterwards. core/member_host_door.mojo `member_host_call` fills one from a member's export blocks after a RESULT
method; the owner of the RESULT handle (the C library's result store, core/result_store.mojo, lane F0) keeps the
value and answers `mojolearn_result_get(result, name, ...)` with `find` then `copy_out`, `mojolearn_result_count` with
`count`. Each array: its name, MEMBER_* dtype, rows, cols and first byte in `bytes` (dense row-major).

Kept in its own small file (no route, no member) so the result store and the native checks import it alone.
Cost: one copy of each array per call that returns a RESULT; nothing for any other call. Serial by nature (one
memcpy per row of a block; core/member_convert.mojo splits a converted copy over row tasks).
"""
from std.memory import unsafe_memcpy
from core.member_abi import MemberMatrix
from core.member_convert import member_convert

#: core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (an adapter's layout bit on a dtype word), restated: that
#: module imports this one (the same value; core/function_schema.mojo restates it too)
comptime _LAYOUT_COLUMN_MAJOR = 256


struct MemberResult(Movable):
    var names: List[String]
    var dtypes: List[Int]
    var rows: List[Int]
    var cols: List[Int]
    var starts: List[Int]
    var bytes: List[UInt8]

    def __init__(out self):
        self.names = List[String]()
        self.dtypes = List[Int]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.starts = List[Int]()
        self.bytes = List[UInt8]()

    def count(self) -> Int:
        return len(self.names)

    def find(self, name: String) -> Int:
        """The index of array `name`, -1 when the result has none."""
        for k in range(len(self.names)):  # small-loop(the arrays of one result: a handful)
            if self.names[k] == name:
                return k
        return -1

    def put(mut self, var name: String, view: MemberMatrix) raises:
        """Copy a HOST view (an export block) in as array `name`, dense row-major (one memcpy per row)."""
        var element = view.element_bytes()
        var rows = view.rows if view.rows > 0 else 0
        var cols = view.cols if view.cols > 0 else 0
        var start = len(self.bytes)
        var row_bytes = cols * element
        self.bytes.resize(start + rows * row_bytes, UInt8(0))
        var base = Int(self.bytes.unsafe_ptr()) + start
        var first = view.data + view.offset * view.stride * element
        for i in range(rows):  # small-loop(the rows of one exported block, once per result)
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + i * row_bytes),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=first + i * view.stride * element),
                          count=row_bytes)
        _ = len(self.bytes)  # written through `base` above
        self.names.append(name^)
        self.dtypes.append(view.dtype)
        self.rows.append(rows)
        self.cols.append(cols)
        self.starts.append(start)

    def copy_out(self, k: Int, dst: Int, dst_bytes: Int, dst_dtype: Int) raises:
        """Array `k` into the caller's `dst` (`dst_bytes` must hold it): its own dtype (`dst_dtype` -1), or the
        dtype the caller names (float32 / float64 / int32 / int64, or-ed with the column-major layout bit), written
        once by core/member_convert.mojo."""
        if k < 0 or k >= len(self.names):
            raise Error("ValueError: mojolearn core: the result has no array " + String(k))
        var rows = self.rows[k]
        var cols = self.cols[k]
        var src = Int(self.bytes.unsafe_ptr()) + self.starts[k]
        var dtype = self.dtypes[k] if dst_dtype < 0 else dst_dtype & (_LAYOUT_COLUMN_MAJOR - 1)
        var need = rows * cols * MemberMatrix(0, 1, 1, dtype).element_bytes()
        if dst_bytes < need:
            raise Error("ValueError: mojolearn core: the result's " + self.names[k] + " needs " + String(need)
                + " bytes, dst holds " + String(dst_bytes))
        if need == 0:
            return
        if dst_dtype < 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=src), count=need)
            return
        var column_major = (dst_dtype & _LAYOUT_COLUMN_MAJOR) != 0 and rows > 1 and cols > 1
        member_convert(src, self.dtypes[k], cols, dst, dtype, rows, cols, column_major)
