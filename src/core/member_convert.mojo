# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
# (the dtype words from their leaf, core/member_dtypes.mojo, 2026-12-14: the same names core/member_abi.mojo re-exports)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_BF16, MEMBER_F16,
    MEMBER_BOOL, MEMBER_I16, MEMBER_U16, MEMBER_U64,
)
from core.member_dtypes import MEMBER_BOOL32  # lane thin4-core (D2): R's 4-byte logical
from core.member_dtypes import MEMBER_DATETIME_NS  # w2-core: a datetime field read as its int64 nanoseconds
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from std.memory import bitcast
from core.nan_canon import NAN_CANON_ON, NAN_CANON_BITS, NAN_CANON_BITS64, NAN_CANON_BITS_F16, NAN_CANON_BITS_BF16


@always_inline
def _int_bits[D: DType]() -> Int:
    """The bit width of integer dtype D (0 for any other: a float or bool D holds every value it is given)."""
    comptime if D == DType.int8 or D == DType.uint8:
        return 8
    elif D == DType.int16 or D == DType.uint16:
        return 16
    elif D == DType.int32 or D == DType.uint32:
        return 32
    elif D == DType.int64 or D == DType.uint64:
        return 64
    else:
        return 0


@always_inline
def _is_unsigned[D: DType]() -> Bool:
    return D == DType.uint8 or D == DType.uint16 or D == DType.uint32 or D == DType.uint64


@always_inline
def member_narrows[S: DType, D: DType]() -> Bool:
    """Whether some value of S does not fit integer dtype D (lane doors-data D1 / P10: every integer D the label
    decode and the output converter write, not only int32 / int64). Compile-time: a widening or same-dtype form
    tests nothing."""
    comptime if _int_bits[D]() == 0 or S == D or S == DType.bool:
        return False
    elif S.is_floating_point():
        return True
    elif _is_unsigned[S]():
        # an unsigned source: fits an unsigned D at least as wide, a signed D strictly wider
        return _int_bits[S]() > _int_bits[D]() or (not _is_unsigned[D]() and _int_bits[S]() >= _int_bits[D]())
    else:
        # a signed source: never fits an unsigned D (its negatives); a signed D at least as wide
        return _is_unsigned[D]() or _int_bits[S]() > _int_bits[D]()


@always_inline
def member_fits[S: DType, D: DType](v: Scalar[S]) -> Bool:
    """`v` has a value of integer dtype D (the dtype the caller asked for): never wrapped. A float must be in D's
    range (NaN and infinity are not); an integer in D's (lane AUDIT-ADMIT: "refuse, do not wrap"; lane doors-data:
    every integer width, signed and unsigned)."""
    comptime if _int_bits[D]() == 0:
        return True
    elif S.is_floating_point():
        var x = Float64(v.cast[DType.float64]())
        # the bounds are powers of two, exact in float64: lo <= x < hi (False for NaN)
        var hi = _hi_f64[D]()
        var lo = Float64(0.0) if _is_unsigned[D]() else -hi
        return Bool(x >= lo) and Bool(x < hi)
    elif _is_unsigned[S]():
        var u = UInt64(v.cast[DType.uint64]())
        return u <= _top_u64[D]()
    else:
        var w = Int64(v.cast[DType.int64]())
        comptime if _is_unsigned[D]():
            return Bool(w >= Int64(0)) and Bool(UInt64(w) <= _top_u64[D]())
        else:
            return Bool(w >= -Int64(_top_u64[D]()) - Int64(1)) and Bool(w <= Int64(_top_u64[D]()))


@always_inline
def _top_u64[D: DType]() -> UInt64:
    """The largest value of integer dtype D as a uint64."""
    comptime if D == DType.uint8:
        return UInt64(255)
    elif D == DType.uint16:
        return UInt64(65535)
    elif D == DType.uint32:
        return UInt64(4294967295)
    elif D == DType.uint64:
        return ~UInt64(0)
    elif D == DType.int8:
        return UInt64(127)
    elif D == DType.int16:
        return UInt64(32767)
    elif D == DType.int32:
        return UInt64(2147483647)
    else:
        return UInt64(9223372036854775807)


@always_inline
def _hi_f64[D: DType]() -> Float64:
    """One past the largest value of integer dtype D, a power of two (exact in float64)."""
    comptime if D == DType.uint8:
        return 256.0
    elif D == DType.uint16:
        return 65536.0
    elif D == DType.uint32:
        return 4294967296.0
    elif D == DType.uint64:
        return 18446744073709551616.0
    elif D == DType.int8:
        return 128.0
    elif D == DType.int16:
        return 32768.0
    elif D == DType.int32:
        return 2147483648.0
    else:
        return 9223372036854775808.0


#: THE refusal of a value an integer output dtype cannot hold (core/member_labels.mojo raises it too).
comptime MEMBER_NARROW_TEXT = "OverflowError: mojolearn core: a value does not fit the integer dtype the caller asked for (refused, never wrapped): ask int64 or float64"


def _convert[S: DType, D: DType, TRUTH: Bool = False, CANON: Bool = False](
        src: Int, src_stride: Int, dst: Int, rows: Int, cols: Int, column_major: Bool, dst_stride: Int = 0) raises:
    """dst (dtype D, dense, row- or column-major; `dst_stride` above 0: rows that many elements apart) <- src (dtype S, row
    stride `src_stride` elements). A value an
    integer D cannot hold (a float64 / float32 into an int32 or int64, an int64 into an int32) is refused, never
    wrapped: the test is compiled only into those narrowing forms (`comptime`), so a widening or same-dtype write
    tests nothing; each task keeps its own verdict word (no shared write), read once after the tasks. `TRUTH` (lane
    core-owed-d: R's logical, MEMBER_BOOL32): each value written as its truth, 1 for v != 0 and 0 otherwise, as a
    bool dst reads it (a byte above 1 written as it was is no canonical TRUE in R)."""
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)
    var verdicts = List[Int32](length=max(tasks, 1), fill=Int32(0))
    var bad = Int(verdicts.unsafe_ptr())
    var width = dst_stride if dst_stride > 0 else cols

    def _rows(t: Int) {imm src, imm src_stride, imm dst, imm rows, imm cols, imm width, imm column_major, imm chunk, imm bad}:
        var s = MutPointer[Scalar[S], MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native output marshaling: this task's rows
            for c in range(cols):  # native output marshaling: one element a cell
                var at = r + c * rows if column_major else r * width + c
                var v = s[unsafe_offset=r * src_stride + c]
                comptime if TRUTH:
                    d[unsafe_offset=at] = Scalar[D](1) if v != Scalar[S](0) else Scalar[D](0)
                else:
                    comptime if member_narrows[S, D]():
                        if not member_fits[S, D](v):
                            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=bad)[unsafe_offset=t] = Int32(1)
                            d[unsafe_offset=at] = Scalar[D](0)
                            continue
                    comptime if CANON and S.is_floating_point() and D.is_floating_point():
                        # a published float (`member_convert_published`): a NaN written as its format's one word,
                        # in this same pass (core/nan_canon.mojo); one compare an element, `identical` only
                        var w = v.cast[D]()
                        d[unsafe_offset=at] = _canon_nan[D]() if w != w else w
                    else:
                        d[unsafe_offset=at] = v.cast[D]()

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    for t in range(len(verdicts)):  # small-loop(one verdict word per row task; all 0 unless a form narrows)
        if verdicts[t] != 0:
            raise Error(MEMBER_NARROW_TEXT)
    _ = len(verdicts)  # written through `bad` above


def member_reorder_words(src: Int, src_stride: Int, dst: Int, rows: Int, cols: Int, words: Int):
    """w7-audit: the same-dtype copy of `member_convert`'s layout rule for an element of `words` uint64 words (a
    complex128 pair: 2), which no scalar dtype holds: dst element (r + c * rows, column-major) <- src element
    (r * src_stride + c), each copied word by word (no bit changes). The same row tasks as `_convert`. Once per
    reordered input (core/member_host_door.mojo `_reorder_once`)."""
    if rows <= 0 or cols <= 0 or words <= 0:
        return
    var tasks = host_predict_task_count_work(rows, rows * cols * words)
    var chunk = host_predict_chunk(rows, tasks)

    def _rows(t: Int) {imm src, imm src_stride, imm dst, imm rows, imm cols, imm words, imm chunk}:
        var s = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst)
        var lo = t * chunk
        var hi = min(lo + chunk, rows)
        for r in range(lo, hi):  # native output marshaling: this task's rows
            for c in range(cols):  # native output marshaling: one element a cell
                var at = (r + c * rows) * words
                var from_at = (r * src_stride + c) * words
                for w in range(words):  # small-loop(the words of one element: two)
                    d[unsafe_offset=at + w] = s[unsafe_offset=from_at + w]

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


@always_inline
def _member_code[S: DType]() -> Int:
    """The MEMBER_ dtype word of a narrow source dtype S that `_to` reaches only through its last branch (-1 for any
    other: no dst word matches it)."""
    comptime if S == DType.int8:
        return MEMBER_I8
    elif S == DType.uint32:
        return MEMBER_U32
    elif S == DType.int16:
        return MEMBER_I16
    elif S == DType.uint16:
        return MEMBER_U16
    elif S == DType.uint64:
        return MEMBER_U64
    elif S == DType.float16:
        return MEMBER_F16
    else:
        return -1


def _to[S: DType, CANON: Bool](src: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                               column_major: Bool) raises:
    if dst_dtype == MEMBER_F64:
        _convert[S, DType.float64, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_F32:
        _convert[S, DType.float32, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_I32:
        _convert[S, DType.int32, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_I64:
        _convert[S, DType.int64, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    else:
        # lane doors-data (D1): a classifier's classes_ / predict in the label dtype of its fit's y. The label tables
        # are int64 (integer and bool labels) or float64 (float16 labels) (core/member_labels.mojo `_encode_numeric`),
        # so only those two sources are compiled into the label dtypes (audit doors-data A: 16 forms, not 11 x 8);
        # every other source keeps the old refusal. One compare more only for a dst that was refused before.
        # lane w3-core (2026-12-12): an int32 source too, through the same narrow dtypes: int32 words holding int8 codes
        # (R's integers: linalg.dequantize_int8 codes, dequantize_int15 hi / lo, lowbit.Int8Weight codes) or bfloat16
        # bits (lowbit.BF16Weight) into an int8 / uint16 input, converted once with the range refusal (`member_fits`,
        # never wrapped). (lane w3-audit: folded onto `_to_label`, which held the same int8 / uint16 forms)
        comptime if S == DType.int64 or S == DType.float64 or S == DType.int32:
            _to_label[S, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
        elif S == DType.uint8:
            # lane core-audit (thin7-core's bool attributes): one-byte flags (a U8 / BOOL source) written as booleans,
            # v != 0, by the same row tasks (was a serial loop of its own in member_schema_run `_copy_converted`)
            if dst_dtype == MEMBER_BOOL:
                _convert[S, DType.bool, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
            elif dst_dtype == MEMBER_U8:
                # core-owed-a (2026-12-11; adapter audit cxa-adapters-a: R / MATLAB image.resize of a uint8 image,
                # conformal.classification_*_score's U8 sets): a one-byte source into a uint8 dst, the bytes as they
                # are (was refused "not dtype 4": every one-byte source to a one-byte dst). Same row tasks
                _convert[S, DType.uint8, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
            elif dst_dtype == MEMBER_BOOL32:
                # core-owed-a: R's logical answer of a one-byte flag output as int32 words; core-owed-d: each byte's
                # truth, 0 / 1 (a uint8 source above 1 was written as itself: no canonical TRUE)
                _convert[S, DType.int32, True, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
            else:
                raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32, int64, bool, "
                    + "uint8 or R's logical, not dtype " + String(dst_dtype))
        else:
            if dst_dtype == _member_code[S]():
                # lane w5-jrm (2026-12-12; julia.log linalg.quantize_int8 "not dtype 10"): a narrow source (int8
                # codes, uint32 counts, int16 / uint16 / uint64 / float16 words) into a dst of its OWN dtype, the words
                # as they are in the caller's layout (a Julia Matrix asks column-major: every such output was refused).
                # Same row tasks, one compare more only for a dst that was refused before
                _convert[S, S, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
            else:
                raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32 or int64, "
                    + "not dtype " + String(dst_dtype))


def _to_label[S: DType, CANON: Bool](src: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                                     column_major: Bool) raises:
    """An int64 / float64 source (a classifier's label table), or an int32 one (R's integer codes / bits into a narrow
    input), into a label dtype (lane doors-data D1: bool, int8 /
    int16, uint8 / 16 / 32 / 64, float16: numpy's np.unique keeps y's dtype); an integer value the dtype cannot hold
    is refused (`member_narrows` / `member_fits`), a bool written v != 0. Reached only by a caller asking one of these
    dtypes."""
    if dst_dtype == MEMBER_BOOL:
        _convert[S, DType.bool, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_I8:
        _convert[S, DType.int8, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_I16:
        _convert[S, DType.int16, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_U8:
        _convert[S, DType.uint8, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_U16:
        _convert[S, DType.uint16, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_U32:
        _convert[S, DType.uint32, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_U64:
        _convert[S, DType.uint64, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_F16:
        _convert[S, DType.float16, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    elif dst_dtype == MEMBER_BOOL32:
        # lane thin4-core (D2): R's logical labels, 0 / 1 as int32 words (the label table's 0 / 1 values; core-owed-d:
        # written as each value's truth, as the bool dst above, so no label is ever a non-canonical TRUE)
        _convert[S, DType.int32, True, CANON=CANON](src, src_stride, dst, rows, cols, column_major)
    else:
        raise Error("TypeError: mojolearn core: an output is written as float32, float64, int32, int64, bool, int8, "
            + "int16, uint8, uint16, uint32, uint64 or float16, not dtype " + String(dst_dtype))


def member_convert(src: Int, src_dtype: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int, cols: Int,
                   column_major: Bool) raises:
    """`src` (rows x cols of `src_dtype`, row stride `src_stride` elements) into the caller's dense `dst` of
    `dst_dtype`, row- or column-major (module note). Once per output; row tasks inside. The words as converted: for
    an input or an internal copy (an output the caller receives goes through `member_convert_published`)."""
    _member_convert[False](src, src_dtype, src_stride, dst, dst_dtype, rows, cols, column_major)


def member_convert_columns(src: Int, src_dtype: Int, dst: Int, dst_stride: Int, rows: Int, cols: Int) raises:
    """A dense rows x cols block of float32 or float64 (`src_dtype`) into `cols` neighbouring columns of float64 rows
    `dst_stride` elements apart, from `dst` on: one output's part of a wider answer. Once per part; row tasks inside."""
    if rows <= 0 or cols <= 0:
        return
    if src_dtype == MEMBER_F64:
        _convert[DType.float64, DType.float64](src, cols, dst, rows, cols, False, dst_stride)
    elif src_dtype == MEMBER_F32:
        _convert[DType.float32, DType.float64](src, cols, dst, rows, cols, False, dst_stride)
    else:
        raise Error("TypeError: mojolearn core: a part of a float64 answer is float32 or float64, not dtype "
                    + String(src_dtype))


def member_convert_published(src: Int, src_dtype: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int,
                             cols: Int, column_major: Bool) raises:
    """`member_convert` for words the CALLER receives (an output, a RESULT field read into its buffer, a fitted
    attribute): in `identical` a float NaN is written as its format's one word in the same pass (core/nan_canon.mojo,
    one compare an element of a float-to-float conversion; an integer source or destination compiles no test). In
    `fast` it is `member_convert`."""
    _member_convert[NAN_CANON_ON](src, src_dtype, src_stride, dst, dst_dtype, rows, cols, column_major)


@always_inline
def _canon_nan[D: DType]() -> Scalar[D]:
    """The one NaN word of float format D (core/nan_canon.mojo): float32 0x7FC00000, float64 0x7FF8000000000000,
    float16 0x7E00, bfloat16 0x7FC0."""
    comptime if D == DType.float64:
        return rebind[Scalar[D]](bitcast[DType.float64](NAN_CANON_BITS64))
    elif D == DType.float16:
        return rebind[Scalar[D]](bitcast[DType.float16](NAN_CANON_BITS_F16))
    elif D == DType.bfloat16:
        return rebind[Scalar[D]](bitcast[DType.bfloat16](NAN_CANON_BITS_BF16))
    else:
        return rebind[Scalar[D]](bitcast[DType.float32](NAN_CANON_BITS))


def _member_convert[CANON: Bool](src: Int, src_dtype: Int, src_stride: Int, dst: Int, dst_dtype: Int, rows: Int,
                                 cols: Int, column_major: Bool) raises:
    if rows <= 0 or cols <= 0:
        return
    if src_dtype == MEMBER_F32:
        _to[DType.float32, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_F64:
        _to[DType.float64, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_I32:
        _to[DType.int32, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_I64:
        _to[DType.int64, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_U8:
        # a uint8 SOURCE (audit-p3-f6b SN-U8IN: fingerprint / mask bytes, a U8 field read into a wider dst): read
        # unsigned, as numpy reads it
        _to[DType.uint8, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_U32:
        _to[DType.uint32, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)  # audit-p3-f6b SN-U32 (chem counts)
    elif src_dtype == MEMBER_I8:
        _to[DType.int8, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)  # int8 codes read wider (f3a D1)
    elif src_dtype == MEMBER_BF16:
        # lane fnfix2: bfloat16 BITS (Python's uint16 arrays: to_bf16's and BF16Weight's `bits`) read into a wider dst
        # as their unsigned integer values, as numpy reads a uint16 array into float64 / int64 (0x3F80 -> 16256); the
        # bits are never widened as floats here (that is from_bf16's job). RESULT reads of such a field were refused.
        _to[DType.uint16, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    # lane doors-data D1: a classifier's labels of the label dtypes beyond the core reals (a dense y of bool, int16,
    # uint16, uint64 or float16) widened once for the encoder (core/member_labels.mojo `_widen_labels`)
    elif src_dtype == MEMBER_BOOL:
        _to[DType.uint8, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)  # one byte, 0 false
    elif src_dtype == MEMBER_I16:
        _to[DType.int16, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_U16:
        _to[DType.uint16, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_U64:
        _to[DType.uint64, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_F16:
        _to[DType.float16, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)
    elif src_dtype == MEMBER_BOOL32:
        _to[DType.int32, CANON](src, src_stride, dst, dst_dtype, rows, cols, column_major)  # lane thin4-core: R's logical
    elif src_dtype == MEMBER_DATETIME_NS:
        # w2-core (wave 2; r.log resample.resample datetime cases, the Mojo runner): a datetime field (resample's
        # rows of a datetime64[ns] array) read as its stored int64 nanoseconds; asked as a datetime it is those same
        # words (was refused "not dtype 15" whatever the caller asked). Same row tasks, one compare per output
        _to[DType.int64, CANON](src, src_stride, dst, MEMBER_I64 if dst_dtype == MEMBER_DATETIME_NS else dst_dtype, rows,
                         cols, column_major)
    else:
        raise Error("TypeError: mojolearn core: the core converts float32, float64, int32, int64, uint8, uint32, "
            + "int8, uint16 (bfloat16 bits), bool, int16, uint16, uint64 and float16 words, not dtype "
            + String(src_dtype))
