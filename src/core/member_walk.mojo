# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE WALK'S COMMON PART (lane w19-core, 2026-12-12).

A member that saves its fitted state for the core (core/member_meta_archive.mojo `_save_member`: a state hand-over, a
state blob, pickling, a fitted clone, a META's nested state, a move between device columns) answers EXPORT with
MEMBER_BLOCK_BY_INDEX: index 0 .. count - 1, each a host view of one fitted block under its NAME, `out_cols` the count;
the load hands every block back by that name to IMPORT, the last with MEMBER_IMPORT_DONE, which checks the state
complete and marks it fitted. What every such member wrote for itself (the index's range check, the name table, a
block view of a list, the copy of an imported block with its size and dtype check: hdbscan/hdbscan_member.mojo,
x_cluster/xcluster_member.mojo each kept one) is here, once; the member keeps only its block list and its completion.

Cost: nothing on a fit, predict or transform; once per block per save or load (one view, or one copy of the block).
"""
from std.memory import unsafe_memcpy
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, member_dtype_bytes


def walk_name(names: List[Int], index: Int, owner: String) raises -> Int:
    """The block NAME at walk `index` of a state whose walk is `names` (in order), refused in words outside it."""
    if index < 0 or index >= len(names):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the fitted " + owner + " state has " + String(len(names)) + " fitted blocks, not block "
            + String(index))
    return names[index]


@always_inline
def _view[dt: DType](values: List[Scalar[dt]], rows: Int, cols: Int, code: Int) -> MemberMatrix:
    """A host view of `values` as rows x cols of `code`; an empty list is an empty block (0 rows, no address), which
    `walk_take_*` reads back as an empty list."""
    if len(values) == 0:
        return MemberMatrix(0, 0, cols, code)
    return MemberMatrix(Int(values.unsafe_ptr()), rows, cols, code)


def walk_view_f32(values: List[Float32], rows: Int, cols: Int) -> MemberMatrix:
    return _view[DType.float32](values, rows, cols, MEMBER_F32)


def walk_view_f64(values: List[Float64], rows: Int, cols: Int) -> MemberMatrix:
    return _view[DType.float64](values, rows, cols, MEMBER_F64)


def walk_view_i32(values: List[Int32], rows: Int, cols: Int) -> MemberMatrix:
    return _view[DType.int32](values, rows, cols, MEMBER_I32)


def walk_view_i64(values: List[Int64], rows: Int, cols: Int) -> MemberMatrix:
    return _view[DType.int64](values, rows, cols, MEMBER_I64)


def walk_row_f32(values: List[Float32]) -> MemberMatrix:
    """`values` as one row (1 x len), the form of a vector block; empty: the empty block."""
    return _view[DType.float32](values, 1, len(values), MEMBER_F32)


def walk_row_f64(values: List[Float64]) -> MemberMatrix:
    return _view[DType.float64](values, 1, len(values), MEMBER_F64)


def walk_row_i32(values: List[Int32]) -> MemberMatrix:
    return _view[DType.int32](values, 1, len(values), MEMBER_I32)


@always_inline
def _take[dt: DType](x: MemberMatrix, code: Int, count: Int, owner: String, what: String, name: String) raises \
        -> List[Scalar[dt]]:
    """One imported block copied out: its rows x cols words of `code`, dense on the host; `count` >= 0 the size it
    must have (an empty block is always taken: the walk's form of a block the state holds no words of), -1 any size.
    Refused in words otherwise. One copy."""
    var n = (x.rows if x.rows > 0 else 0) * (x.cols if x.cols > 0 else 0)
    if n > 0 and (not x.dense_host(code) or (count >= 0 and n != count)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + owner + " state's " + what + " block is "
            + (String(count) + " " if count >= 0 else String("")) + "dense host " + name + " values")
    var out = List[Scalar[dt]](unsafe_uninit_length=n)  # unfilled: every word is copied below
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=x.data),
                      count=n)
    return out^


def walk_take_f32(x: MemberMatrix, owner: String, what: String, count: Int = -1) raises -> List[Float32]:
    return _take[DType.float32](x, MEMBER_F32, count, owner, what, "float32")


def walk_take_f64(x: MemberMatrix, owner: String, what: String, count: Int = -1) raises -> List[Float64]:
    return _take[DType.float64](x, MEMBER_F64, count, owner, what, "float64")


def walk_take_scalars(x: MemberMatrix, owner: String, count: Int) raises -> List[Float64]:
    """The SCALARS block of a walk: exactly `count` float64 words (never empty: a state's scalars always hold their
    words), refused in words otherwise. lane w21-audit (fold): the take and its exact-count refusal were written out
    in x_cluster/xcluster_member.mojo, mixedmodels/mixedmodels_member.mojo, statespace/statespace_member.mojo and
    tsa/prophet_member_form.mojo. One copy."""
    var words = walk_take_f64(x, owner, "scalars", count)
    if len(words) != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + owner + " state's scalars block is " + String(count)
            + " dense host float64 values")
    return words^


def walk_take_i32(x: MemberMatrix, owner: String, what: String, count: Int = -1) raises -> List[Int32]:
    return _take[DType.int32](x, MEMBER_I32, count, owner, what, "int32")


def walk_take_i64(x: MemberMatrix, owner: String, what: String, count: Int = -1) raises -> List[Int64]:
    return _take[DType.int64](x, MEMBER_I64, count, owner, what, "int64")


def walk_take_text(x: MemberMatrix, owner: String, what: String) raises -> String:
    """One imported TEXT block (its UTF-8 bytes, a NUL after them: the export form of a name) as the text before the
    NUL. Refused in words when it is not dense host bytes or not UTF-8. One copy."""
    var n = (x.rows if x.rows > 0 else 0) * (x.cols if x.cols > 0 else 0)
    if n > 0 and (member_dtype_bytes(x.dtype) != 1 or not x.dense_host(x.dtype)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + owner + " state's " + what + " block is dense host text bytes")
    var bytes = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=x.data)
    var length = 0
    while length < n and bytes[unsafe_offset=length] != 0:  # small-loop(the bytes of one name, once per imported text)
        length += 1
    if length == 0:
        return String("")
    return String(from_utf8=Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=x.data),
                                 length=length))


def walk_take_words(x: MemberMatrix, owner: String, what: String) raises -> List[Float64]:
    """One imported block of ANY element dtype copied, byte for byte, into float64 words (the last one zero-padded): the
    storage of a member that keeps every block as words with the block's dtype beside it (mixedmodels: groups_ in its
    labels' own dtype, int64 or TEXT bytes). Dense on the host or refused in words. One copy."""
    var n = (x.rows if x.rows > 0 else 0) * (x.cols if x.cols > 0 else 0)
    var eb = member_dtype_bytes(x.dtype)
    if n > 0 and (eb == 0 or not x.dense_host(x.dtype)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the " + owner + " state's " + what + " block is a dense host array")
    var nbytes = n * eb
    var out = List[Float64](length=(nbytes + 7) // 8, fill=0.0)
    if nbytes > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=x.data), count=nbytes)
    return out^
