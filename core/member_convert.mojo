# SPDX-License-Identifier: Apache-2.0
"""AN OUTPUT IN THE CALLER'S DTYPE AND LAYOUT, WRITTEN ONCE BY THE CORE (lane CORE-ADMIT, 2026-12-05). Python-free.

A member writes its outputs, and keeps its fitted blocks, row-major in its own dtype (float32 / int32 outputs;
float32 / float64 / int64 blocks). An adapter whose language holds other dtypes or another layout (R's
column-major doubles and int32, Julia, Fortran-order arrays) names what it wants and the core writes it ONCE:

  member_convert(src, src_dtype, src_stride, dst, dst_dtype, rows, cols, column_major)
      rows x cols elements of src (row i at `src + i * src_stride` elements) into the caller's dense `dst`,
      converted element by element (a float widens or narrows as Mojo's cast does; an int widens; a float64 /
      int64 into an int32 is the caller's choice of dtype for values that fit, e.g. R's integer counts: a value
      that does not fit, NaN included, is REFUSED with MEMBER_NARROW_TEXT, never wrapped; lane AUDIT-ADMIT),
      row-major or column-major (`column_major`: element (i, j) at i + j * rows).

Callers: core/member_host_door.mojo `_out_close` (a call's or a fit's output) and core/member_schema_run.mojo
`schema_attribute_copy` (a fitted attribute read by name). The rows are independent: split into contiguous row
tasks over the host's cores (core/host_predict_threads.mojo, its grain floor), the written words do not depend on
the split.
"""
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_BF16
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk


@always_inline
def member_fits[S: DType, D: DType](v: Scalar[S]) -> Bool:
    """`v` has a value of integer dtype D (an int32 or int64 the caller asked for): never wrapped. A float must be
    in D's range (NaN and infinity are not); an int64 in int32's (lane AUDIT-ADMIT: "refuse, do not wrap")."""
    comptime if S.is_floating_point():
        var x = Float64(v.cast[DType.float64]())
        comptime if D == DType.int32:
            return Bool(x >= -2147483648.0) and Bool(x <= 2147483647.0)  # False for NaN
        else:
            return Bool(x >= -9223372036854775808.0) and Bool(x < 9223372036854775808.0)
    else:
        var w = Int64(v.cast[DType.int64]())
        return Bool(w >= Int64(-2147483648)) and Bool(w <= Int64(2147483647))


#: THE refusal of a value an integer output dtype cannot hold (core/member_labels.mojo raises it too).
comptime MEMBER_NARROW_TEXT = "OverflowError: mojolearn core: a value does not fit the integer dtype the caller asked for (refused, never wrapped): ask int64 or float64"


def _convert[S: DType, D: DType](src: Int, src_stride: Int, dst: Int, rows: Int, cols: Int, column_major: Bool) raises:
    """dst (dtype D, dense, row- or column-major) <- src (dtype S, row stride `src_stride` elements). A value an
    integer D cannot hold (a float64 / float32 into an int32 or int64, an int64 into an int32) is refused, never
    wrapped: the test is compiled only into those narrowing forms (`comptime`), so a widening or same-dtype write
    tests nothing; each task keeps its own verdict word (no shared write), read once after the tasks."""
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)
    var verdicts = List[Int32](length=max(tasks, 1), fill=Int32(0))
    var bad = Int(verdicts.unsafe_ptr())

    def _rows(t: Int) {imm src, imm src_stride, imm dst, imm rows, imm cols, imm column_major, imm chunk, imm bad}:
        var s = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native output marshaling: this task's rows
            for c in range(cols):  # native output marshaling: one element a cell
                var at = r + c * rows if column_major else r * cols + c
                var v = s[r * src_stride + c]
                comptime if (D == DType.int32 and S != DType.int32) or (D == DType.int64 and S.is_floating_point()):
                    if not member_fits[S, D](v):
                        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=bad)[t] = Int32(1)
                        d[at] = Scalar[D](0)
                        continue
                d[at] = v.cast[D]()

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    for t in range(len(verdicts)):  # small-loop(one verdict word per row task; all 0 unless a form narrows)
        if verdicts[t] != 0:
            raise Error(MEMBER_NARROW_TEXT)
    _ = len(verdicts)  # written through `bad` above


def _to[S: DType](src: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                  column_major: Bool) raises:
    if dst_dtype == MEMBER_F64:
        _convert[S, DType.float64](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_F32:
        _convert[S, DType.float32](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_I32:
        _convert[S, DType.int32](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_I64:
        _convert[S, DType.int64](src, src_stride, dst, rows, cols, column_major)
    else:
        raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32 or int64, not dtype "
            + String(dst_dtype))


def member_convert(src: Int, src_dtype: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                   column_major: Bool) raises:
    """`src` (rows x cols of `src_dtype`, row stride `src_stride` elements) into the caller's dense `dst` of
    `dst_dtype`, row- or column-major (module note). Once per output; row tasks inside."""
    if rows <= 0 or cols <= 0:
        return
    if src_dtype == MEMBER_F32:
        _to[DType.float32](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_F64:
        _to[DType.float64](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_I32:
        _to[DType.int32](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_I64:
        _to[DType.int64](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_U8:
        # a uint8 SOURCE (audit-p3-f6b SN-U8IN: fingerprint / mask bytes, a U8 field read into a wider dst): read
        # unsigned, as numpy reads it
        _to[DType.uint8](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_U32:
        _to[DType.uint32](src, src_stride, dst, dst_dtype, rows, cols, column_major)  # audit-p3-f6b SN-U32 (chem counts)
    elif src_dtype == MEMBER_I8:
        _to[DType.int8](src, src_stride, dst, dst_dtype, rows, cols, column_major)  # int8 codes read wider (f3a D1)
    elif src_dtype == MEMBER_BF16:
        # lane fnfix2: bfloat16 BITS (Python's uint16 arrays: to_bf16's and BF16Weight's `bits`) read into a wider dst
        # as their unsigned integer values, as numpy reads a uint16 array into float64 / int64 (0x3F80 -> 16256); the
        # bits are never widened as floats here (that is from_bf16's job). RESULT reads of such a field were refused.
        _to[DType.uint16](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    else:
        raise Error("TypeError: mojolearn core: the core converts float32, float64, int32, int64, uint8, uint32, "
            + "int8 and uint16 (bfloat16 bits) words, not dtype " + String(src_dtype))
