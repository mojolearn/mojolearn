# SPDX-License-Identifier: Apache-2.0
"""THE DATA-SIZED OUTPUTS OF ONE MEMBER CALL (lane R1 READER-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 2.6
"ragged outputs", 4.2 "RESULT handles"). Python-free.

A member method whose outputs' sizes are known only after the call (radius_neighbors' distances and indices) writes
them as export blocks of its state; core/member_host_door.mojo `member_host_call` copies each block ONCE into a
`ResultArray` of the ONE result store (core/result_store.mojo, lane F0), so the state may change afterwards. The
caller of `member_host_call` (the C library, lane W1) hands the list to `result_mint(-1, arrays^)` and answers
`mojolearn_result_get` / `_count` / `_free` through that store's `result_at` / `result_field` / `result_copy` /
`result_release`, the same calls as a function's RESULT.

Lane P3-R1-AUDIT: this file held a second result type (`MemberResult`: names, dtypes, rows, cols, starts, bytes with
its own find / copy_out) beside the store's `ResultArray`; the C library would have converted one into the other (a
second copy per RESULT call). Deleted: one result type, one copy. Recoverable at 8d2d120d92.

Kept in its own small file (no route, no member) so the native checks import it alone.
Cost: one copy of each array per call that returns a RESULT (one memcpy per row of a block); nothing for any other
call. Serial by nature (a handful of rows-copies per result).
"""
from std.memory import unsafe_memcpy
from core.member_abi import MemberMatrix, MEMBER_HOME_HOST
from core.result_store import ResultArray
from core.member_schema_types import SCHEMA_DTYPE_TEXT


def member_result_array(var name: String, view: MemberMatrix, rank: Int) raises -> ResultArray:
    """A HOST view (a member's export block, any row stride) copied dense row-major into a `ResultArray` named
    `name`, in the store's shape words: `rank` 2 a `rows` x `cols` matrix; `rank` 1 a vector of rows * cols
    elements (`cols` 0); `rank` 0 a scalar (1 x 0). `rank` -1: 2 when the block has several columns and several rows,
    else 1. The block's own dtype (MEMBER_*) is kept. A view that is not host words is refused in words (never read
    as host memory)."""
    if view.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: the result array " + name + " was exported as device words; a "
            + "RESULT copies host words")
    if (view.dtype & 255) == SCHEMA_DTYPE_TEXT:
        # lane P1c (W-4; applied by lane wire-core): a TEXT export block is NUL-ended values (1 x bytes; 0 x 0 none):
        # the field is TEXT with `rows` = its NUL count, as core/fn_entry_kit.mojo `field_text` makes it. One compare
        # for every other dtype
        var count = (view.rows if view.rows > 0 else 0) * (view.cols if view.cols > 0 else 0)
        var bytes = List[UInt8](length=count, fill=UInt8(0))
        var values = 0
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data + view.offset * view.stride)
        for k in range(count):  # small-loop(the bytes of one text block, once per result)
            bytes[k] = src[k]
            if src[k] == 0:
                values += 1
        return ResultArray(name^, SCHEMA_DTYPE_TEXT, 1, values, 0, bytes^)
    var element = view.element_bytes()
    var rows = view.rows if view.rows > 0 else 0
    var cols = view.cols if view.cols > 0 else 0
    var row_bytes = cols * element
    var data = List[UInt8](length=rows * row_bytes, fill=UInt8(0))
    var base = Int(data.unsafe_ptr())
    var first = view.data + view.offset * view.stride * element
    for i in range(rows):  # small-loop(the rows of one exported block, once per result)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + i * row_bytes),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=first + i * view.stride * element),
                      count=row_bytes)
    _ = len(data)  # written through `base` above
    var shape = rank
    if shape == -2:
        # the MEMBER's rank (an output of "shape": "member" / "rank": "call": audit-p3-n-mixbayes R1-I, the ONE form
        # audit-p3-n-geo S-B's kriging grids use too): the exported view's `steps` word says it: > 0 rank 3 (rows,
        # steps, cols / steps), 0 rank 2, -1 rank 1, -2 rank 0
        if view.steps > 0 and cols % view.steps == 0:
            var three = ResultArray(name^, view.dtype, 3, rows, cols, data^)
            var extents: List[Int] = [rows, view.steps, cols // view.steps]
            three.shape = extents^
            return three^
        shape = 2 if view.steps == 0 else (1 if view.steps == -1 else 0)
    elif shape < 0:
        shape = 2 if rows > 1 and cols > 1 else 1
    if shape == 2:
        return ResultArray(name^, view.dtype, 2, rows, cols, data^)
    if shape == 0:
        return ResultArray(name^, view.dtype, 0, 1, 0, data^)
    return ResultArray(name^, view.dtype, 1, rows * cols, 0, data^)
