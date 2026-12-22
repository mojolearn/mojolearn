# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE ARRAY ADMISSION FOR EVERY ADAPTER (lane core-admission, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows
1, 2 and 3; Andrew: "can we just have everything go in core?"). Python-free; no call into any language.

Before this file every adapter decided, in its own code, how a foreign array reaches the core: the rank refusal and
its words (python_capi `_shape_refusal`, julia "2D array" x8, R, MATLAB), the dtype a value of another type is
converted into (`_target_dtype`: bool / float16 / small integers -> float64 or int64, complex64 / complex128, "the
argument's only integer dtype"), the copy of a strided, negative-stride or Fortran-order array into C order
(`_to_numpy`, julia `_matrix_arg`, MATLAB `as_float`), and the unit conversion of a datetime of any unit to
nanoseconds (`_x_given_in`, `_datetimes_value`, julia `_ns`, go `NewTimes`, MATLAB `nanoseconds`). Each is a decision,
a validation or a conversion: the core's. An adapter now only DESCRIBES its array (layout).

THE DESCRIPTOR (`mojolearn_strided`, ADMIT_STRIDED_WORDS int64 words, passed where the dense pointer goes with
ADMIT_LAYOUT_STRIDED or-ed into the dtype word; borrowed for the call):
  word 0   data      the address of element (0, 0, ...) (numpy's __array_interface__ data[0] plus its offset)
  word 1   dtype     the caller's element type: a MOJOLEARN_DTYPE_* (F32 F64 I32 I64 U8 F16 BF16 U32 I8 C64 C128
                     DATETIME_NS) or one of the words only a descriptor carries: ADMIT_DTYPE_BOOL 16, _I16 17, _U16 18,
                     _U64 19, _DATETIME 20 (int64 ticks of word 3's unit), _DATETIME_F64 21 (float64 ticks of
                     word 3's unit, NaN NaT: R's POSIXct seconds; lane core-asks AC-2)
  word 2   rank      0 .. 8
  word 3   unit      ADMIT_DTYPE_DATETIME's unit, numpy's NPY_DATETIMEUNIT number (Y 0, M 1, W 2, D 4, h 5, m 6,
                     s 7, ms 8, us 9, ns 10, ps 11, fs 12, as 13); 0 for every other dtype
  word 4   flags     ADMIT_STRIDED_SWAP 1: the elements are in the other byte order (numpy ">f8" on a little-endian host);
                     ADMIT_STRIDED_EPOCH_RATA_DIE 2 (lane adapters-cost round 2): an ADMIT_DTYPE_DATETIME's ticks count
                     from 0000-12-31T00:00:00 (Rata Die day 0: Julia's DateTime milliseconds, Python's date ordinals),
                     not from 1970-01-01; the core shifts them once (`admission_epoch_shift_ticks`), no adapter does;
                     ADMIT_STRIDED_INT_NA 4 (lane old-python-core r3 NA): int32 elements whose INT32_MIN is the
                     missing value (R's NA_integer_, and NA of R's logical, whose storage is the same int32 0 / 1; dtype
                     I32, or BOOL32 for R's logical): read as NaN, converted once into the argument's float dtype
                     (`_admit_int_na`), no adapter does; where the argument reads integers (lane w64-r-int-arrays) an
                     array with no NA is taken as any int32 array (`_first_int_na`, one scan), an NA refused where
                     only whole numbers are taken; also I64 elements whose INT64_MIN is the missing value
                     (bit64::integer64's NA), read the same way (was refused by R's adapter in its own words)
  word 5   count     ADMIT_DTYPE_DATETIME's unit multiplier (numpy datetime64[10s]: 10); 0 or 1 for one unit
  words 6 .. 13      the extents (rank of them; the rest 0)
  words 14 .. 21     the BYTE strides (rank of them; any sign; the rest 0)

THE RULE (`admission_array`; Python's `_array_in` / `_to_numpy`, its order of checks and its words):
  1. the rank must be one the argument takes (`ndims`, bit 1 << rank): else ValueError in `_shape_refusal`'s words.
  2. an element type the argument takes (`accept`, bit 1 << MOJOLEARN_DTYPE_*) whose layout is dense C order (or, a
     rank-2 one, dense Fortran order: answered with MEMBER_LAYOUT_COLUMN_MAJOR, which the core's casts read) is taken
     BY POINTER: no copy, as before.
  3. a datetime of any unit, where the argument takes DATETIME_NS, is converted ONCE to nanoseconds (NaT kept as
     INT64_MIN; a finer unit floored, as numpy's astype('datetime64[ns]')); an int64 array is never read as ticks.
     A FLOAT64 date-time (_DATETIME_F64) of a fixed-length unit: whole ticks and the fraction apart, the fraction
     rounded to the nearest nanosecond with a half up (`admission_datetime_f64_ns`); NaN is NaT; a value outside
     int64 nanoseconds refused in words naming its element.
  4. a kind the argument cannot take (complex where it takes real numbers, a datetime where it takes none) is refused
     in Python's TypeError words.
  5. any other array is converted ONCE, C order, into `_target_dtype`'s dtype (`admission_target_dtype`); with
     `final_f32` (a member X the door then casts to float32) a value that would go to float64 goes straight to
     float32 (one pass in place of numpy's float64 copy and the door's cast).
  6. a converted value the argument still does not take is refused in Python's words naming what it takes.

THE WRITE-BACK (lane w682c, 2026-12-23; `admission_write_back`): an array the call WRITES in place (a function's
"inplace" array: nn.init's tensor, clip_grad_norm_'s gradients, an out=; a method's INOUT block array: an optimizer's
parameters and gradients) that rule 2 could not take by pointer for its LAYOUT alone (a strided view, negative
strides, the other byte order, a column-major array of rank 3 or more) is admitted in its own dtype into the private
C-order copy as any array is (`values_in` False for an array the call writes whole and never reads: the copy is only
allocated), the call works on the copy, and after the call SUCCEEDED the copy is written back once into the caller's
memory through the descriptor's byte strides and byte order: the inverse of `_convert` for a copy of the caller's own
dtype (one raw word an element, so it is exact), row tasks over the host's cores. A refused or failing call writes
nothing back: the caller's array is as it was. Refused in words before anything is read (`admission_writable_refusal`):
a broadcast view (a zero stride along an axis of more than one element: its elements share memory, as NumPy refuses a
write to a broadcast array), a view whose elements overlap (audit w682d: an as_strided stride smaller than what the
axes below it span), two planes (MOJOLEARN_STRIDED_IMAG_PLANE) and Rata Die ticks (their copy is not the caller's
words). The caller refuses an array the admission converted to ANOTHER dtype (its values could not be written back as
they were read). Audit w682d: two in-place arrays of one call that share memory are refused when either is written
back from a private copy (`admission_byte_span`; core/function_call.mojo `_written_alias_refusal`,
`_cast_alias_refusal`): the answer would depend on the write-back order. Two written directly stay the caller's to
keep apart, as before.

CARE: once per array per public call, never inside a member loop. A dense array of an accepted dtype pays the
descriptor read and the layout test (a handful of compares) and no copy, as the adapter's pointer path did. A converted
array pays ONE pass, split into contiguous row tasks over the host's cores (core/host_predict_threads.mojo, its grain
floor), each element converted on its own by the core's cast bits (core/cast_in.mojo), so the split moves no bit; the
adapters' numpy copy (one serial pass) and, with `final_f32`, the door's second pass are gone. Bits: an int64 / uint64
X above 2**53 is rounded once to float32 where numpy then the door rounded twice (bits change; same on every column:
the conversion is host code).
"""
from std.memory import bitcast
from std.math import floor
from core.admitted_input import admitted_raw_word
from core.cast_in import (
    CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL, CAST_KIND_BFLOAT, cast_f32_bits,
    f64_to_f32_bits, f32_to_f64_bits, f16_to_f32_bits, bf16_to_f32_bits,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BF16, MEMBER_U32, MEMBER_I8, MEMBER_C64,
    MEMBER_C128, MEMBER_DATETIME_NS,
)
from core.member_abi import MEMBER_BOOL32  # lane thin5-core (D2 e): named in the refusal words
# lane core11: the methods' X forms, for `admission_x_ranks` (member_schema_types imports nothing: no cycle)
from core.member_schema_types import (
    METHOD_X_VECTOR_ROW, METHOD_X_VECTOR_COLUMN, METHOD_X_LEAD_ROWS, METHOD_X_ANY_RANK, METHOD_X_IMAGES,
    METHOD_X_FIELD2, METHOD_X_FIELD3_COMPLEX,
)
from core.checked_size import checked_mul  # lane w461 (safe input): the extents' product and its bytes cannot wrap

#: core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR (the C API's MOJOLEARN_LAYOUT_COLUMN_MAJOR); not imported: the
#: door imports this module
comptime ADMIT_LAYOUT_COLUMN_MAJOR = 256
#: Or-ed into a dtype word: the pointer is a `mojolearn_strided` descriptor (module note). 2048: above the column-major
#: 256, ARRAY_INOUT 512 and LAYOUT_SPARSE 1024 bits.
comptime ADMIT_LAYOUT_STRIDED = 2048
comptime ADMIT_STRIDED_WORDS = 22
comptime ADMIT_STRIDED_SWAP = 1
#: word 4 flag: an ADMIT_DTYPE_DATETIME counted from Rata Die day 0 (0000-12-31T00:00:00), the module note's word 4
comptime ADMIT_STRIDED_EPOCH_RATA_DIE = 2
#: word 4 flag (lane old-python-core r3 NA): int32 elements whose INT32_MIN is NaN (R's integer and logical NA), the
#: module note's word 4; capi MOJOLEARN_STRIDED_INT_NA
comptime ADMIT_STRIDED_INT_NA = 4
#: word 4 (lane core-forms, B7; capi MOJOLEARN_STRIDED_IMAG_PLANE): a C64 / C128 array given as TWO PLANES, `data` the
#: real one and word 5 the imaginary one's address (0: all zero), the strides those of one part (`_admit_imag_plane`)
comptime ADMIT_STRIDED_IMAG_PLANE = 8
#: word 4 (lane w701), the core's own mark, never a caller's word: a host DLPack tensor its producer marked READ_ONLY
#: (core/dlpack_in.mojo `dlpack_describe`). Every reader takes the array as before; an array the call WRITES in place is
#: refused (`admission_writable_refusal`), so the tensor's memory is never written
comptime ADMIT_STRIDED_READ_ONLY = 16
#: R's NA_integer_ / NA_LOGICAL: INT32_MIN
comptime _INT_NA = Int32(-2147483647) - Int32(1)
#: bit64::integer64's NA: INT64_MIN (read with ADMIT_STRIDED_INT_NA on an I64 array)
comptime _INT64_NA = Int64(-9223372036854775807) - Int64(1)
#: days from Rata Die day 0 (0000-12-31) to 1970-01-01 (Julia's Dates.UNIXEPOCH / 86400000; date(1970,1,1).toordinal())
comptime ADMIT_RATA_DIE_DAYS_TO_1970 = 719163

#: MOJOLEARN_DTYPE_F16 (core/member_abi.mojo names no constant for it)
comptime ADMIT_DTYPE_F16 = 6
#: element types only a descriptor carries (the adapter's own types, converted by the core)
comptime ADMIT_DTYPE_BOOL = 16
comptime ADMIT_DTYPE_I16 = 17
comptime ADMIT_DTYPE_U16 = 18
comptime ADMIT_DTYPE_U64 = 19
comptime ADMIT_DTYPE_DATETIME = 20
#: lane core-asks (AC-2): FLOAT64 ticks of word 3's unit x word 5's count (R's POSIXct: double seconds since 1970);
#: NaN is NaT. Converted ONCE to nanoseconds where the argument takes DATETIME_NS (`admission_datetime_f64_ns`).
comptime ADMIT_DTYPE_DATETIME_F64 = 21
#: lane w8-core (capi MOJOLEARN_DTYPE_TIMEDELTA): int64 DURATION ticks of word 3's unit x word 5's count (numpy
#: timedelta64; NaT INT64_MIN). Taken only AS GIVEN, in its unit, where the argument takes it (a function array whose
#: dtypes list "DATETIME": resample); anywhere else refused in words (a duration is no date-time and no real number)
comptime ADMIT_DTYPE_TIMEDELTA = 23

#: numpy's NPY_DATETIMEUNIT numbers (word 3)
comptime ADMIT_UNIT_Y = 0
comptime ADMIT_UNIT_M = 1
comptime ADMIT_UNIT_W = 2
comptime ADMIT_UNIT_D = 4
comptime ADMIT_UNIT_H = 5
comptime ADMIT_UNIT_MIN = 6
comptime ADMIT_UNIT_S = 7
comptime ADMIT_UNIT_MS = 8
comptime ADMIT_UNIT_US = 9
comptime ADMIT_UNIT_NS = 10
comptime ADMIT_UNIT_PS = 11
comptime ADMIT_UNIT_FS = 12
comptime ADMIT_UNIT_AS = 13

#: `accept` masks (bit 1 << MOJOLEARN_DTYPE_*) of the adapters' accept tuples
comptime ADMIT_ACCEPT_CORE_REALS = 15  # F32 F64 I32 I64 (python_capi _CORE_REALS: every member X / y / weights)
comptime ADMIT_ACCEPT_FLOATS = 3      # F32 F64 (python_capi _FLOATS)
#: python_capi _GIVEN_CODES: F32 F64 I32 I64 U8 U32 I8 C64 C128, plus DATETIME_NS (a "given" X takes datetimes)
comptime ADMIT_ACCEPT_GIVEN = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12) | (1 << 15)
#: `ndims` masks (bit 1 << rank)
comptime ADMIT_RANK_1 = 2
comptime ADMIT_RANK_2 = 4
comptime ADMIT_RANK_1_OR_2 = 6

#: NaT (numpy's datetime64 "not a time")
comptime _NAT = Int64(-9223372036854775807) - Int64(1)
comptime _NS_PER_DAY = Int64(86400000000000)

#: element kinds of the converter (CAST_KIND_* for real numbers, these two beyond them)
comptime _KIND_COMPLEX = 5
comptime _KIND_TIME = 6
comptime _KIND_DURATION = 7  # lane w8-core: ADMIT_DTYPE_TIMEDELTA, copied in its unit only

comptime _WordsP = MutPointer[Int64, MutUntrackedOrigin]


struct AdmittedArray(Copyable, Movable):
    """An admitted array as the core's entries take it: `address` (the caller's own words, or the core's copy in the
    `held` list the caller keeps alive), `rows` x `cols` (a vector rows x 1; rank 0 one element; rank above 2 its
    row-major flat view: rows its first extent), the dtype WORD (a MOJOLEARN_DTYPE_*, or-ed with
    ADMIT_LAYOUT_COLUMN_MAJOR for a Fortran-order matrix taken by pointer), its `rank` and whether the core copied it."""
    var address: Int
    var rows: Int
    var cols: Int
    var dtype: Int
    var rank: Int
    var copied: Bool

    def __init__(out self, address: Int, rows: Int, cols: Int, dtype: Int, rank: Int, copied: Bool):
        self.address = address
        self.rows = rows
        self.cols = cols
        self.dtype = dtype
        self.rank = rank
        self.copied = copied


# ---- row 1: the rank refusal


def admission_rank_text(arg: String, got: Int, ndims: Int) -> String:
    """python_capi `_shape_refusal`'s words for an array of rank `got` where `arg` takes the ranks of `ndims` (bit
    1 << rank): the 1-D-for-a-matrix hint, else "<arg> must have 1 or 2 dimensions, got 3". Once per refusal."""
    if (ndims & ADMIT_RANK_2) != 0 and got == 1:
        return ("ValueError: Expected a 2D array for " + arg + ", got a 1D array instead: reshape it with "
                + "array.reshape(-1, 1) for one feature, or array.reshape(1, -1) for one sample")
    if got == 0 and arg == "y":
        # audit deleted-doors-audit (table re-read G1 row 11): scikit-learn's `_num_samples` words and class for a 0-d
        # target, as the deleted door raised them (old bindings/msel_member_units_door.mojo:873-874). Refusal path only
        return "TypeError: Singleton array cannot be considered a valid collection."
    var listed = String("")
    for n in range(9):  # small-loop(the nine ranks, once per refusal)
        if (ndims & (1 << n)) != 0:
            if listed.byte_length() > 0:
                listed += " or "
            listed += String(n)
    var plural = String("") if ndims == ADMIT_RANK_1 else String("s")
    return "ValueError: " + arg + " must have " + listed + " dimension" + plural + ", got " + String(got)


def admission_x_ranks(x_vector: Int, given: Bool) -> Int:
    """The ranks (bit 1 << rank) a member call's strided X is admitted at: ONE rule for the call (capi `_strided_in`)
    and its sizing (capi `_member_output_form_x_locked`), so a refused rank meets the same admission words in both
    (lane core11, py-thin's sizing item). `x_vector` is the method's SchemaMethod.x_vector (core/member_schema_types
    METHOD_X_*), `given` the kind's MEMBER_X_AS_GIVEN. Lane thin2-core (row 23): a rank-1 X for a method that states
    its form; lane thin4-core (D1 a): a number for a column method, ranks 2 .. 8 for x_lead_rows, 0 .. 8 for x_any_rank;
    lane thin7-core (X4): a CNN's (n, c, h, w) images. Lane core11 (py-thin R2): an X taken AS GIVEN of rank 1 is one
    column, n x 1, as python_capi `_x_given_in`'s dense pointer gave it (rows, 1); this module answers a vector as
    rows x 1, the form the call keeps. A few compares, once per call."""
    var x_ranks = ADMIT_RANK_2 | 8
    if x_vector == METHOD_X_VECTOR_ROW:
        x_ranks |= ADMIT_RANK_1
    elif x_vector == METHOD_X_VECTOR_COLUMN:
        x_ranks |= ADMIT_RANK_1 | 1
    elif x_vector == METHOD_X_LEAD_ROWS:
        x_ranks = 508  # ranks 2 .. 8 (bits 2 .. 8)
    elif x_vector == METHOD_X_ANY_RANK:
        x_ranks = 511  # ranks 0 .. 8
    elif x_vector == METHOD_X_IMAGES:
        # admitted as n rows of c * h * w C-order columns (the admission's flat view; converted once when not C order)
        x_ranks |= 16
    elif x_vector >= METHOD_X_FIELD2 and x_vector <= METHOD_X_FIELD3_COMPLEX:
        x_ranks = 508  # lane fix-convc-audit (THE FIELD FORM): ranks 2 .. 8, the field X's trailing axes
    elif given:
        x_ranks |= ADMIT_RANK_1
    return x_ranks


def admission_rank_check(arg: String, got: Int, ndims: Int) raises:
    """Refuses rank `got` for `arg` in `_shape_refusal`'s words (the entries of a typed adapter that passes a rank
    beside a dense pointer). One compare per array per call."""
    if got < 0 or got > 8 or (ndims & (1 << got)) == 0:
        raise Error(admission_rank_text(arg, got, ndims))


# ---- row 2: element types


@always_inline
def admission_item_bytes(code: Int) -> Int:
    """Bytes per element of a descriptor's dtype (0: not an element type)."""
    if code == MEMBER_F64 or code == MEMBER_I64 or code == MEMBER_C64 or code == MEMBER_DATETIME_NS:
        return 8
    if code == ADMIT_DTYPE_U64 or code == ADMIT_DTYPE_DATETIME or code == ADMIT_DTYPE_DATETIME_F64:
        return 8
    if code == ADMIT_DTYPE_TIMEDELTA:
        return 8
    if code == MEMBER_F32 or code == MEMBER_I32 or code == MEMBER_U32 or code == MEMBER_BOOL32:
        return 4  # (lane core12: R's 4-byte logical, BOOL32, an element type of a described y)
    if code == ADMIT_DTYPE_F16 or code == MEMBER_BF16 or code == ADMIT_DTYPE_I16 or code == ADMIT_DTYPE_U16:
        return 2
    if code == MEMBER_U8 or code == MEMBER_I8 or code == ADMIT_DTYPE_BOOL:
        return 1
    if code == MEMBER_C128:
        return 16
    return 0


@always_inline
def _kind(code: Int) -> Int:
    """numpy's dtype kind as the converter reads it: CAST_KIND_* for a real number, _KIND_COMPLEX, _KIND_TIME; -1 none."""
    if code == MEMBER_F32 or code == MEMBER_F64 or code == ADMIT_DTYPE_F16:
        return CAST_KIND_FLOAT
    if code == MEMBER_BF16:
        return CAST_KIND_BFLOAT
    if code == MEMBER_I32 or code == MEMBER_I64 or code == MEMBER_I8 or code == ADMIT_DTYPE_I16:
        return CAST_KIND_SIGNED
    if code == MEMBER_BOOL32:
        # lane core12 (last-g2 FOR core 6): R's 4-byte logical read as the int32 it is stored as (taken as given by a y
        # that takes it; converted, its NA INT32_MIN stays a value the labels / targets path refuses, never true)
        return CAST_KIND_SIGNED
    if code == MEMBER_U8 or code == MEMBER_U32 or code == ADMIT_DTYPE_U16 or code == ADMIT_DTYPE_U64:
        return CAST_KIND_UNSIGNED
    if code == ADMIT_DTYPE_BOOL:
        return CAST_KIND_BOOL
    if code == MEMBER_C64 or code == MEMBER_C128:
        return _KIND_COMPLEX
    if code == MEMBER_DATETIME_NS or code == ADMIT_DTYPE_DATETIME or code == ADMIT_DTYPE_DATETIME_F64:
        return _KIND_TIME
    if code == ADMIT_DTYPE_TIMEDELTA:
        return _KIND_DURATION
    return -1


def _unit_text(unit: Int) -> String:
    if unit == ADMIT_UNIT_Y:
        return "Y"
    if unit == ADMIT_UNIT_M:
        return "M"
    if unit == ADMIT_UNIT_W:
        return "W"
    if unit == ADMIT_UNIT_D:
        return "D"
    if unit == ADMIT_UNIT_H:
        return "h"
    if unit == ADMIT_UNIT_MIN:
        return "m"
    if unit == ADMIT_UNIT_S:
        return "s"
    if unit == ADMIT_UNIT_MS:
        return "ms"
    if unit == ADMIT_UNIT_US:
        return "us"
    if unit == ADMIT_UNIT_NS:
        return "ns"
    if unit == ADMIT_UNIT_PS:
        return "ps"
    if unit == ADMIT_UNIT_FS:
        return "fs"
    if unit == ADMIT_UNIT_AS:
        return "as"
    return "generic"


def admission_dtype_name(code: Int, unit: Int = ADMIT_UNIT_NS, count: Int = 1) -> String:
    """numpy's str(dtype) of a descriptor's element type (the refusal words name it)."""
    if code == MEMBER_F32:
        return "float32"
    if code == MEMBER_F64:
        return "float64"
    if code == MEMBER_I32:
        return "int32"
    if code == MEMBER_I64:
        return "int64"
    if code == MEMBER_U8:
        return "uint8"
    if code == ADMIT_DTYPE_F16:
        return "float16"
    if code == MEMBER_BF16:
        return "bfloat16"
    if code == MEMBER_U32:
        return "uint32"
    if code == MEMBER_I8:
        return "int8"
    if code == MEMBER_C64:
        return "complex64"
    if code == MEMBER_C128:
        return "complex128"
    if code == ADMIT_DTYPE_BOOL:
        return "bool"
    if code == MEMBER_BOOL32:
        # lane thin5-core (D2 e): R's 4-byte logical labels (lane core12: a described y takes them too)
        return "bool32 (4-byte logical)"
    if code == ADMIT_DTYPE_I16:
        return "int16"
    if code == ADMIT_DTYPE_U16:
        return "uint16"
    if code == ADMIT_DTYPE_U64:
        return "uint64"
    if code == MEMBER_DATETIME_NS:
        return "datetime64[ns]"
    if code == ADMIT_DTYPE_DATETIME:
        return "datetime64[" + (String(count) if count > 1 else String("")) + _unit_text(unit) + "]"
    if code == ADMIT_DTYPE_DATETIME_F64:
        return "float64 date-time[" + (String(count) if count > 1 else String("")) + _unit_text(unit) + "]"
    if code == ADMIT_DTYPE_TIMEDELTA:
        return "timedelta64[" + (String(count) if count > 1 else String("")) + _unit_text(unit) + "]"
    return "dtype " + String(code)


def _typestr(code: Int) -> String:
    """python_capi `_TYPESTR` (the words of the "takes ... here" refusal)."""
    if code == MEMBER_F32:
        return "<f4"
    if code == MEMBER_F64:
        return "<f8"
    if code == MEMBER_I32:
        return "<i4"
    if code == MEMBER_I64:
        return "<i8"
    if code == MEMBER_U8:
        return "|u1"
    if code == MEMBER_BF16:
        return "<u2"
    if code == MEMBER_U32:
        return "<u4"
    if code == MEMBER_I8:
        return "|i1"
    if code == MEMBER_C64:
        return "<c8"
    if code == MEMBER_C128:
        return "<c16"
    return String(code)


@always_inline
def _takes(accept: Int, code: Int) -> Bool:
    return code >= 0 and code < 63 and (accept & (1 << code)) != 0


def admission_target_dtype(kind: Int, accept: Int, integer_to: Bool) -> Int:
    """python_capi `_target_dtype`: the ONE dtype an array of `kind` is converted into when the argument does not
    take its own. Complex data (or a complex-only argument) complex128 / complex64; integer or bool data int64 where
    taken and `integer_to` says so; integer data of an argument that takes no float its first integer dtype of
    (I64, I32, U32, U8, I8); else float64, or float32 when only that is taken."""
    var complex_ok = _takes(accept, MEMBER_C64) or _takes(accept, MEMBER_C128)
    var reals = (accept & ADMIT_ACCEPT_CORE_REALS) != 0
    if kind == _KIND_COMPLEX or (complex_ok and not reals):
        return MEMBER_C128 if _takes(accept, MEMBER_C128) else MEMBER_C64
    var integral = kind == CAST_KIND_BOOL or kind == CAST_KIND_SIGNED or kind == CAST_KIND_UNSIGNED
    if integral and integer_to and _takes(accept, MEMBER_I64):
        return MEMBER_I64
    if integral and not _takes(accept, MEMBER_F64) and not _takes(accept, MEMBER_F32):
        var order: List[Int] = [MEMBER_I64, MEMBER_I32, MEMBER_U32, MEMBER_U8, MEMBER_I8]
        for i in range(len(order)):  # small-loop(five dtypes, once per converted array)
            if _takes(accept, order[i]):
                return order[i]
    if not _takes(accept, MEMBER_F64) and _takes(accept, MEMBER_F32):
        return MEMBER_F32
    return MEMBER_F64


# ---- row 3: datetimes


def admission_days_from_civil(year: Int, month: Int, day: Int) -> Int:
    """Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's days_from_civil; numpy's calendar)."""
    var y = year - (1 if month <= 2 else 0)
    var era = y // 400
    var yoe = y - era * 400
    var mp = month - 3 if month > 2 else month + 9
    var doy = (153 * mp + 2) // 5 + day - 1
    var doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


@always_inline
def admission_datetime_ns(ticks: Int64, unit: Int, count: Int) -> Int64:
    """One datetime64 value of `unit` x `count` as nanoseconds (numpy's astype('datetime64[ns]')): NaT stays NaT; a
    calendar unit (years, months) through the civil calendar; a finer unit than ns floored."""
    if ticks == _NAT:
        return _NAT
    var v = Int(ticks) * (count if count > 1 else 1)
    if unit == ADMIT_UNIT_Y:
        return Int64(admission_days_from_civil(1970 + v, 1, 1)) * _NS_PER_DAY
    if unit == ADMIT_UNIT_M:
        return Int64(admission_days_from_civil(1970 + v // 12, v % 12 + 1, 1)) * _NS_PER_DAY
    if unit == ADMIT_UNIT_W:
        return Int64(v) * Int64(7) * _NS_PER_DAY
    if unit == ADMIT_UNIT_D:
        return Int64(v) * _NS_PER_DAY
    if unit == ADMIT_UNIT_H:
        return Int64(v) * Int64(3600000000000)
    if unit == ADMIT_UNIT_MIN:
        return Int64(v) * Int64(60000000000)
    if unit == ADMIT_UNIT_S:
        return Int64(v) * Int64(1000000000)
    if unit == ADMIT_UNIT_MS:
        return Int64(v) * Int64(1000000)
    if unit == ADMIT_UNIT_US:
        return Int64(v) * Int64(1000)
    if unit == ADMIT_UNIT_PS:
        return Int64(v // 1000)
    if unit == ADMIT_UNIT_FS:
        return Int64(v // 1000000)
    if unit == ADMIT_UNIT_AS:
        return Int64(v // 1000000000)
    return Int64(v)  # ns


def admission_ns_per_tick(unit: Int, count: Int, arg: String) raises -> Int64:
    """THE OUTPUT DIRECTION (parity-wiring, adapters-cost W1 left: Julia's get_params turned the core's nanoseconds back
    into its own ticks): the nanoseconds of one tick of `unit` x `count`, a fixed-length unit from a day to a nanosecond
    (a calendar unit or a week, or a tick finer than a nanosecond, refused in words: the core keeps nanoseconds). Once
    per read."""
    var per = Int64(0)
    if unit == ADMIT_UNIT_D:
        per = _NS_PER_DAY
    elif unit == ADMIT_UNIT_H:
        per = Int64(3600000000000)
    elif unit == ADMIT_UNIT_MIN:
        per = Int64(60000000000)
    elif unit == ADMIT_UNIT_S:
        per = Int64(1000000000)
    elif unit == ADMIT_UNIT_MS:
        per = Int64(1000000)
    elif unit == ADMIT_UNIT_US:
        per = Int64(1000)
    elif unit == ADMIT_UNIT_NS:
        per = Int64(1)
    else:
        raise Error("TypeError: " + arg + ": date-times are answered in a day, hour, minute, second, millisecond, "
            + "microsecond or nanosecond tick, not '" + _unit_text(unit) + "'")
    return per * Int64(count if count > 1 else 1)


@always_inline
def admission_ns_ticks(ns: Int64, per: Int64, shift: Int64) -> Int64:
    """One nanosecond value as ticks of `per` nanoseconds (floored, numpy's astype of a coarser unit) plus `shift` (the
    epoch's ticks: admission_epoch_shift_ticks, 0 for 1970); NaT stays NaT."""
    if ns == _NAT:
        return _NAT
    return ns // per + shift


def admission_epoch_shift_ticks(source: Int, unit: Int, count: Int, arg: String) raises -> Int64:
    """THE RATA DIE EPOCH (word 4's ADMIT_STRIDED_EPOCH_RATA_DIE; lane adapters-cost round 2: Julia's `_ns` did this in
    the adapter): the ticks of `unit` x `count` from Rata Die day 0 (0000-12-31T00:00:00) to 1970-01-01, which the
    conversion subtracts from every tick before its unit is read. An int64 date-time (ADMIT_DTYPE_DATETIME) of a
    fixed-length unit from a day to a microsecond only: a calendar unit (years, months) or a week has no whole tick
    count to 1970 here, and 719163 days in nanoseconds or finer do not fit int64; each refused in words. Once per
    array per call."""
    if source != ADMIT_DTYPE_DATETIME:
        raise Error("TypeError: " + arg + ": the Rata Die epoch flag describes int64 date-time ticks only, not "
            + admission_dtype_name(source, unit, count) + " values")
    var per_day = Int64(0)
    if unit == ADMIT_UNIT_D:
        per_day = 1
    elif unit == ADMIT_UNIT_H:
        per_day = 24
    elif unit == ADMIT_UNIT_MIN:
        per_day = 1440
    elif unit == ADMIT_UNIT_S:
        per_day = 86400
    elif unit == ADMIT_UNIT_MS:
        per_day = 86400000
    elif unit == ADMIT_UNIT_US:
        per_day = 86400000000
    else:
        raise Error("TypeError: " + arg + " holds date-times of unit '" + _unit_text(unit) + "' counted from Rata Die"
            + " day 0: the core takes a day, hour, minute, second, millisecond or microsecond tick there")
    var n = Int64(count if count > 1 else 1)
    var ticks = per_day * Int64(ADMIT_RATA_DIE_DAYS_TO_1970)
    if ticks % n != 0:
        raise Error("ValueError: " + arg + ": a tick of " + String(n) + " x '" + _unit_text(unit)
            + "' does not divide the days from Rata Die day 0 to 1970")
    return ticks // n


def admission_datetime_f64_unit_ns(unit: Int, count: Int, arg: String) raises -> Int64:
    """Nanoseconds in one tick of a FLOAT64 date-time of `unit` x `count` (lane core-asks AC-2). A fixed-length unit
    only (W, D, h, m, s, ms, us, ns): a float64 count of calendar years or months has no one length, and a tick
    finer than a nanosecond is not a whole number of them; both refused in words. Once per array per call."""
    var per = Int64(0)
    if unit == ADMIT_UNIT_W:
        per = Int64(7) * _NS_PER_DAY
    elif unit == ADMIT_UNIT_D:
        per = _NS_PER_DAY
    elif unit == ADMIT_UNIT_H:
        per = Int64(3600000000000)
    elif unit == ADMIT_UNIT_MIN:
        per = Int64(60000000000)
    elif unit == ADMIT_UNIT_S:
        per = Int64(1000000000)
    elif unit == ADMIT_UNIT_MS:
        per = Int64(1000000)
    elif unit == ADMIT_UNIT_US:
        per = Int64(1000)
    elif unit == ADMIT_UNIT_NS:
        per = Int64(1)
    else:
        raise Error("TypeError: " + arg + " holds float64 date-times of unit '" + _unit_text(unit)
            + "': the core takes float64 ticks of W, D, h, m, s, ms, us or ns")
    var n = count if count > 1 else 1
    if n > 1 and Int(per) > 9223372036854775807 // n:
        raise Error("ValueError: " + arg + ": a float64 date-time unit of " + String(n) + " x '" + _unit_text(unit)
            + "' is outside int64 nanoseconds")
    return per * Int64(n)


@always_inline
def admission_datetime_f64_ns(x: Float64, per: Int64, mut ns: Int64) -> Bool:
    """One FLOAT64 date-time `x` (ticks of `per` nanoseconds; `admission_datetime_f64_unit_ns`) as int64 nanoseconds
    into `ns` (lane core-asks AC-2; the R glue's rule, moved here). THE ROUNDING RULE: the whole ticks and the fraction
    apart, so the whole part stays exact (a double of nanoseconds near today is past 2**53): ns = floor(x) * per +
    the fraction (x - floor(x), exact in float64) times per, rounded to the nearest nanosecond with a half up (C's
    llround of a non-negative value, the R glue's). NaN is NaT. False when the value is outside int64 nanoseconds
    (INT64_MIN + 1 .. INT64_MAX, exactly) or infinite: the caller refuses it in words."""
    if x != x:
        ns = _NAT
        return True
    # lane audit-core: the bound is int64 itself (INT64_MIN + 1 .. INT64_MAX; INT64_MIN is NaT), checked exactly. The
    # old bound (|ns| < 9.2e18, the R glue's +-9.2e9 s) refused valid times near 2262 in words saying "outside int64",
    # and divided by `per` for every element; now one multiply and one compare per element, the exact integer test
    # only for a value within one tick of the edge.
    if not (x >= Float64(-9223372036854775808.0) and x < Float64(9223372036854775808.0)):
        return False  # infinite, or no int64 tick count
    var p = Int(per)
    var pf = Float64(p)
    var whole = floor(x)
    var part = (x - whole) * pf
    var rounded = floor(part)
    if part - rounded >= 0.5:
        rounded += 1.0
    var w = Int(whole)
    var r = Int(rounded) if rounded < pf else p  # 0 .. per
    var approx = whole * pf
    if approx > Float64(-9.2e18) and approx + pf < Float64(9.2e18):
        ns = Int64(w * p + r)  # far from the edge: no overflow
        return True
    var hi = 9223372036854775807 // p  # edge path only
    if w > hi or w < -hi - 1:
        return False
    if w >= 0:
        if r > 9223372036854775807 - w * p:
            return False
        ns = Int64(w * p + r)
        return True
    if w >= -hi:
        ns = Int64(w * p + r)  # w * p >= -INT64_MAX: above NaT
        return True
    var base = (w + 1) * p  # w == -hi - 1: (w + 1) * p >= -INT64_MAX
    if r - p < -9223372036854775807 - base:
        return False  # would reach INT64_MIN (NaT) or below
    ns = Int64(base + (r - p))
    return True


# ---- the converter (one element; every element on its own, so the row split moves no bit)


@always_inline
def _load(address: Int, item: Int, swap: Bool) -> UInt64:
    if swap:
        return admitted_raw_word[True](address, item)
    return admitted_raw_word[False](address, item)


@always_inline
def _store(address: Int, width: Int, value: UInt64):
    if width == 8:
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)[] = value
    elif width == 4:
        MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)[] = UInt32(value & UInt64(0xFFFFFFFF))
    elif width == 2:
        MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=address)[] = UInt16(value & UInt64(0xFFFF))
    else:
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[] = UInt8(value & UInt64(0xFF))


@always_inline
def _sext(raw: UInt64, item: Int) -> UInt64:
    if item >= 8:
        return raw
    var bits = UInt64(item * 8)
    if (raw & (UInt64(1) << (bits - 1))) != 0:
        return raw | (~UInt64(0) << bits)
    return raw


@always_inline
def _f64_bits(raw: UInt64, kind: Int, item: Int) -> UInt64:
    """The float64 bits of one real element (numpy's astype(float64): exact for every integer up to 2**53, correctly
    rounded above it)."""
    if kind == CAST_KIND_FLOAT:
        if item == 8:
            return raw
        if item == 4:
            return f32_to_f64_bits(raw)
        return f32_to_f64_bits(UInt64(f16_to_f32_bits(raw)))
    if kind == CAST_KIND_BFLOAT:
        return f32_to_f64_bits(UInt64(bf16_to_f32_bits(raw)))
    if kind == CAST_KIND_BOOL:
        return bitcast[DType.uint64](Float64(1.0) if raw != 0 else Float64(0.0))
    if kind == CAST_KIND_SIGNED:
        return bitcast[DType.uint64](bitcast[DType.int64](_sext(raw, item)).cast[DType.float64]())
    return bitcast[DType.uint64](raw.cast[DType.float64]())


@always_inline
def _real_word(raw: UInt64, kind: Int, item: Int, source: Int, target: Int) -> UInt64:
    """One real element as the target dtype's word (the low bytes stored)."""
    if target == source:
        return raw  # the same dtype: a strided or byte-swapped array laid out in C order
    if target == MEMBER_F32:
        return UInt64(cast_f32_bits(raw, kind, item))
    if target == MEMBER_F64:
        return _f64_bits(raw, kind, item)
    # an integer target (integer or bool data only: `admission_target_dtype`): numpy's astype, wrapped to its width
    if kind == CAST_KIND_BOOL:
        return UInt64(1) if raw != 0 else UInt64(0)
    if kind == CAST_KIND_SIGNED:
        return _sext(raw, item)
    return raw


def admission_int_checked(kind: Int, item: Int, source: Int, target: Int) -> Bool:
    """P10 (lane doors-data; the deleted door admitted_input_unpack.mojo:505 `admit_ids`: "holds an id outside int64 /
    int32", never wrapped): whether some integer of `source` (`kind`, `item` bytes) does not fit the INTEGER `target`
    the conversion writes (a uint64 into int64, an int64 into int32, a negative into an unsigned target, ...). Decided
    ONCE per converted array: an array whose every value fits (a widening, bool data, a float target) pays nothing per
    element beyond one predictable Bool test inside the conversion pass it already runs."""
    if target == source or (kind != CAST_KIND_SIGNED and kind != CAST_KIND_UNSIGNED):
        return False
    if kind == CAST_KIND_UNSIGNED and item == 8 and (target == MEMBER_F32 or target == MEMBER_F64):
        # audit doors-data K (ADDITIONS, the deleted door host_kernel_inference_native_unpack.mojo:60 via
        # host_sparse_uint64_bound): a uint64 array read as floats went through int64 first, so a word above 2^63 - 1
        # was refused "int too big to convert", never read; decided here once, tested in the same pass
        return True
    var bits = admission_item_bytes(target) * 8
    var signed_target = target == MEMBER_I64 or target == MEMBER_I32 or target == MEMBER_I8 or target == ADMIT_DTYPE_I16
    var unsigned_target = (target == MEMBER_U8 or target == MEMBER_U32 or target == ADMIT_DTYPE_U16
                           or target == ADMIT_DTYPE_U64)
    if not signed_target and not unsigned_target:
        return False  # a float, complex or date-time target: no integer range
    var src_bits = item * 8
    if kind == CAST_KIND_SIGNED:
        return unsigned_target or src_bits > bits
    return src_bits > bits or (signed_target and src_bits >= bits)


@always_inline
def _int_fits(raw: UInt64, kind: Int, item: Int, target: Int) -> Bool:
    """One integer element (its raw `item`-byte word, `kind` signed or unsigned) fits the integer `target` (a float
    target: a uint64 word at most 2^63 - 1, `admission_int_checked`'s one float case)."""
    if target == MEMBER_F32 or target == MEMBER_F64:
        return raw <= UInt64(9223372036854775807)
    var bits = admission_item_bytes(target) * 8
    var unsigned_target = (target == MEMBER_U8 or target == MEMBER_U32 or target == ADMIT_DTYPE_U16
                           or target == ADMIT_DTYPE_U64)
    if kind == CAST_KIND_SIGNED:
        var v = bitcast[DType.int64](_sext(raw, item))
        if unsigned_target:
            return v >= 0 and (bits >= 64 or v < (Int64(1) << Int64(bits)))
        if bits >= 64:
            return True
        var half = Int64(1) << Int64(bits - 1)
        return v >= -half and v < half
    # unsigned data
    if unsigned_target:
        return bits >= 64 or raw < (UInt64(1) << UInt64(bits))
    return raw < (UInt64(1) << UInt64(bits - 1))


@always_inline
def _convert_one(src: Int, kind: Int, item: Int, source: Int, swap: Bool, target: Int, width: Int, dst: Int,
                 unit: Int, count: Int, per: Int64, shift: Int64, checked: Bool = False) -> Bool:
    """Element at `src` into the target's element at `dst`. False for a float64 date-time outside int64
    nanoseconds (`per`: its tick's nanoseconds; 0 for every other source), and (P10, `checked`: the array's
    `admission_int_checked`) for an integer the integer target cannot hold, which is then written 0 and refused by
    the caller after the pass, never wrapped. `shift`: the ticks from the described epoch to 1970
    (`admission_epoch_shift_ticks`; 0 for a 1970 epoch), subtracted from an int64 tick that is not NaT."""
    if kind == _KIND_COMPLEX:
        var half = item // 2
        var re = _load(src, half, swap)
        var im = _load(src + half, half, swap)
        if target == MEMBER_C128:
            _store(dst, 8, re if half == 8 else f32_to_f64_bits(re))
            _store(dst + 8, 8, im if half == 8 else f32_to_f64_bits(im))
        else:
            _store(dst, 4, re if half == 4 else UInt64(f64_to_f32_bits(re)))
            _store(dst + 4, 4, im if half == 4 else UInt64(f64_to_f32_bits(im)))
        return True
    if kind == _KIND_TIME:
        if source == ADMIT_DTYPE_DATETIME_F64:
            # lane core-asks (AC-2): float64 ticks, the rounding rule of `admission_datetime_f64_ns`
            var ns_f = Int64(0)
            var inside = admission_datetime_f64_ns(bitcast[DType.float64](_load(src, 8, swap)), per, ns_f)
            _store(dst, 8, bitcast[DType.uint64](ns_f if inside else _NAT))
            return inside
        var ticks = bitcast[DType.int64](_load(src, 8, swap))
        if shift != 0 and ticks != _NAT:
            ticks -= shift  # (the Rata Die epoch to 1970, in the source's own ticks: no overflow of the unit's scaling)
        if target == source:
            # lane w8-core: kept in its own unit (the argument takes ADMIT_DTYPE_DATETIME as given): only the layout,
            # byte order and epoch change
            _store(dst, 8, bitcast[DType.uint64](ticks))
            return True
        var ns = ticks if source == MEMBER_DATETIME_NS else admission_datetime_ns(ticks, unit, count)
        _store(dst, 8, bitcast[DType.uint64](ns))
        return True
    if kind == _KIND_DURATION:
        _store(dst, 8, _load(src, 8, swap))  # lane w8-core: duration ticks in their unit (target == source only)
        return True
    var raw = _load(src, item, swap)
    if target == MEMBER_C128:
        _store(dst, 8, _f64_bits(raw, kind, item))
        _store(dst + 8, 8, UInt64(0))
        return True
    if target == MEMBER_C64:
        _store(dst, 4, UInt64(cast_f32_bits(raw, kind, item)))
        _store(dst + 4, 4, UInt64(0))
        return True
    if checked and not _int_fits(raw, kind, item, target):
        _store(dst, width, UInt64(0))
        return False
    _store(dst, width, _real_word(raw, kind, item, source, target))
    return True


def _convert(desc: Int, data: Int, rank: Int, source: Int, target: Int, swap: Bool, unit: Int, count: Int,
             outer: Int, inner: Int, dst: Int, per: Int64, shift: Int64, arg: String) raises:
    """Every element of the described array into `dst`, C order, as `target`. Row tasks over the host's cores
    (contiguous ranges of the first axis); each element converted on its own. `per`: a float64 date-time's tick in
    nanoseconds (0 otherwise); its first element outside int64 nanoseconds is refused in words after the pass."""
    # parallel: the first axis's rows across host cores (python_capi's numpy copy was one serial pass)
    var kind = _kind(source)
    var item = admission_item_bytes(source)
    var width = admission_item_bytes(target)
    var words = _WordsP(unsafe_from_address=desc)
    var s0 = Int(words[14]) if rank >= 1 else 0
    var s1 = Int(words[15]) if rank >= 2 else 0
    var tasks = host_predict_task_count_work(outer, outer * inner * max(item, 1))
    var chunk = host_predict_chunk(outer, tasks)
    # P10 (lane doors-data): an integer target some source value cannot hold is range-checked in this same pass, decided
    # once here (`admission_int_checked`); every other conversion tests one False Bool per element
    var checked = admission_int_checked(kind, item, source, target)
    # lane core-asks (AC-2): each task's first out-of-range float64 date-time (flat index; -1 none); P10 its first
    # integer outside the target. One list per converted array, sized by the task count (a handful), never per
    # element; one word for every other source (its `_convert_one` never answers False, so no slot is read or written).
    var bad = List[Int](length=max(tasks, 1) if (per != 0 or checked) else 1, fill=-1)
    var bad_at = Int(bad.unsafe_ptr())

    def _rows(t: Int) {imm desc, imm data, imm rank, imm source, imm target, imm swap, imm unit, imm count, imm outer, imm inner, imm dst, imm kind, imm item, imm width, imm s0, imm s1, imm chunk, imm per, imm shift, imm bad_at, imm checked}:
        var lo = t * chunk
        var hi = min(lo + chunk, outer)
        var w = _WordsP(unsafe_from_address=desc)
        var slot = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at + t * 8)
        for r in range(lo, hi):  # native input marshaling: this task's rows of the first axis
            var base = data + r * s0
            var row_dst = dst + r * inner * width
            if rank <= 2:
                for c in range(inner):  # native input marshaling: one row's elements
                    if not _convert_one(base + c * s1, kind, item, source, swap, target, width, row_dst + c * width,
                                        unit, count, per, shift, checked) and slot[] < 0:
                        slot[] = r * inner + c
                continue
            for j in range(inner):  # native input marshaling: one row's elements of a rank-3+ array
                var rest = j
                var at = base
                var axis = rank - 1
                while axis >= 1:  # small-loop(the array's trailing axes, at most seven)
                    var extent = Int(w[6 + axis])
                    at += (rest % extent) * Int(w[14 + axis])
                    rest //= extent
                    axis -= 1
                if not _convert_one(at, kind, item, source, swap, target, width, row_dst + j * width, unit, count,
                                    per, shift, checked) and slot[] < 0:
                    slot[] = r * inner + j

    host_parallelize(_rows, tasks)
    for t in range(len(bad)):  # small-loop(the task slots, once per converted array)
        if bad[t] >= 0:
            if checked and (target == MEMBER_F32 or target == MEMBER_F64):
                # audit doors-data K: the deleted door's words for a uint64 word past int64 read as floats
                raise Error("OverflowError: int too big to convert")
            if checked:
                # P10: the deleted door's words (admitted_input_unpack.mojo:505), with the first element named
                raise Error("ValueError: mojolearn: " + arg + " holds an id outside " + admission_dtype_name(target)
                    + " (element " + String(bad[t] + 1) + ")")
            raise Error("ValueError: " + arg + ": a date-time outside int64 nanoseconds (element "
                + String(bad[t] + 1) + ")")
    _ = bad


@always_inline
def _store_unaligned(address: Int, width: Int, value: UInt64):
    """The low `width` bytes of `value` at `address`, which may sit at any byte (a caller's strided view): one typed
    unaligned store (the write-back's `_store`)."""
    if width == 8:
        MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_store[alignment=1](0, value)
    elif width == 4:
        MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_store[alignment=1](
            0, UInt32(value & UInt64(0xFFFFFFFF)))
    elif width == 2:
        MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=address).unsafe_store[alignment=1](
            0, UInt16(value & UInt64(0xFFFF)))
    else:
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)[] = UInt8(value & UInt64(0xFF))


@always_inline
def _put_back(src: Int, dst: Int, item: Int, part: Int, swap: Bool):
    """One element of the C-order copy at `src` into the caller's element at `dst`, in the caller's byte order: the
    raw word (the copy holds the caller's dtype), its bytes reversed with `swap` (a big-endian read of the native word,
    `_load`, stored natively), a complex element's two parts (`part` bytes each) each on its own."""
    if part == item:
        _store_unaligned(dst, item, _load(src, item, swap))
        return
    _store_unaligned(dst, part, _load(src, part, swap))
    _store_unaligned(dst + part, part, _load(src + part, part, swap))


def admission_writable_refusal(desc: Int) -> String:
    """Lane w682c (module note, THE WRITE-BACK): "" when the described array at `desc` can be written in place (by
    pointer, or through its copy written back after the call), else the reason in words, for the caller's refusal
    ("<argument> is written in place " + it): a zero stride along an axis of more than one element (a broadcast view:
    writing one element writes them all), two planes, Rata Die ticks, a DLPack tensor marked read-only (lane w701: a
    function's in-place array carries no MOJOLEARN_ARRAY_INOUT, so the direct form's own refusal never saw it). Reads
    the descriptor's words only, never an element. Once per in-place described array per call, before its admission."""
    var words = _WordsP(unsafe_from_address=desc)
    var rank = Int(words[2])
    var flags = Int(words[4])
    if (flags & ADMIT_STRIDED_READ_ONLY) != 0:
        return String("and is a DLPack tensor its producer marked read-only: give a writable array")
    if (flags & ADMIT_STRIDED_IMAG_PLANE) != 0:
        return String("and is given as two planes (MOJOLEARN_STRIDED_IMAG_PLANE): give it as one array of complex "
                      + "elements")
    if (flags & ADMIT_STRIDED_EPOCH_RATA_DIE) != 0:
        return String("and holds Rata Die ticks (MOJOLEARN_STRIDED_EPOCH_RATA_DIE): give it in 1970 ticks")
    var axes = min(max(rank, 0), 8)
    for axis in range(axes):  # small-loop(the array's axes: at most 8)
        if Int(words[6 + axis]) > 1 and Int(words[14 + axis]) == 0:
            return ("and is a broadcast view: axis " + String(axis) + " has stride 0, so its "
                    + String(Int(words[6 + axis])) + " elements share one memory place; give it as an array with "
                    + "memory of its own")
    # audit w682d: elements that OVERLAP in memory (an as_strided view whose stride is smaller than what the axes below
    # it span): written back, two elements would write the same bytes and the last one's would be kept. Each axis of
    # more than one element must step past everything the axes of smaller stride reach (item + sum (e_b - 1) |s_b|,
    # ties ordered by axis): sufficient for distinct addresses, and every NumPy, Julia, R and MATLAB view that is not
    # a broadcast passes it. At most 8 x 8 compares of descriptor words, once per in-place described array
    var item = admission_item_bytes(Int(words[1]))
    if item > 0:
        for a in range(axes):  # small-loop(the array's axes: at most 8)
            var ea = Int(words[6 + a])
            if ea <= 1:
                continue
            var sa = abs(Int(words[14 + a]))
            var below = item
            for b in range(axes):  # small-loop(the array's axes: at most 8)
                var eb = Int(words[6 + b])
                var sb = abs(Int(words[14 + b]))
                if b != a and eb > 1 and (sb < sa or (sb == sa and b < a)):
                    below += (eb - 1) * sb
            if sa < below:
                return ("and its elements overlap in memory: axis " + String(a) + " steps " + String(sa)
                        + " bytes where the axes of smaller stride reach " + String(below) + " bytes; give it as an "
                        + "array whose elements each have memory of their own")
    return String("")


def admission_byte_span(desc: Int) -> Tuple[Int, Int]:
    """Audit w682d: the caller's memory a described array reaches: (its lowest byte's address, one past its highest),
    from the descriptor's words only (element (0, 0, ...) at word 0's address, byte strides of any sign); (0, 0) for
    an array of no element. Read to refuse two in-place arrays of one call that share memory when one of them is
    written back from a private copy (core/function_call.mojo `_strided_views`); never per element."""
    var words = _WordsP(unsafe_from_address=desc)
    var lo = Int(words[0])
    var hi = lo + admission_item_bytes(Int(words[1]))
    for axis in range(min(max(Int(words[2]), 0), 8)):  # small-loop(the array's axes: at most 8)
        var extent = Int(words[6 + axis])
        if extent <= 0:
            return (0, 0)
        var reach = (extent - 1) * Int(words[14 + axis])
        if reach < 0:
            lo += reach
        else:
            hi += reach
    return (lo, hi)


def admission_write_back(desc: Int, src: Int):
    """THE WRITE-BACK (module note): the C-order elements at `src` (the admission's copy of the array the descriptor
    at `desc` describes, in its own dtype, as the call left them) written into the caller's memory through the
    descriptor's byte strides (any sign: element (0, 0, ...) at word 0's address) in its byte order (ADMIT_STRIDED_SWAP:
    each element's bytes reversed, a complex element's two parts each). The inverse of `_convert` for a copy of the
    caller's own dtype: one raw word an element, so it is exact. Row tasks over the first axis across the host's cores
    (`_convert`'s split: `host_predict_task_count_work`), each element written on its own, so the split moves no bit.
    Once per such array, after the call that wrote the copy succeeded (never on a refusal or an error)."""
    var words = _WordsP(unsafe_from_address=desc)
    var data = Int(words[0])
    var source = Int(words[1])
    var rank = Int(words[2])
    var swap = (Int(words[4]) & ADMIT_STRIDED_SWAP) != 0
    var item = admission_item_bytes(source)
    var part = item // 2 if _kind(source) == _KIND_COMPLEX else item
    var outer = Int(words[6]) if rank >= 1 else 1
    var inner = 1
    for axis in range(1, rank):  # small-loop(the trailing axes)
        inner *= Int(words[6 + axis])
    if outer * inner == 0 or item == 0:
        return
    var s0 = Int(words[14]) if rank >= 1 else 0
    var s1 = Int(words[15]) if rank >= 2 else 0
    # parallel: the first axis's rows across host cores, as the copy was read (`_convert`)
    var tasks = host_predict_task_count_work(outer, outer * inner * item)
    var chunk = host_predict_chunk(outer, tasks)

    def _rows(t: Int) {imm desc, imm data, imm src, imm rank, imm swap, imm item, imm part, imm outer, imm inner, imm s0, imm s1, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, outer)
        var w = _WordsP(unsafe_from_address=desc)
        for r in range(lo, hi):  # native output marshaling: this task's rows of the first axis
            var base = data + r * s0
            var row_src = src + r * inner * item
            if rank <= 2:
                for c in range(inner):  # native output marshaling: one row's elements
                    _put_back(row_src + c * item, base + c * s1, item, part, swap)
                continue
            for j in range(inner):  # native output marshaling: one row's elements of a rank-3+ array
                var rest = j
                var at = base
                var axis = rank - 1
                while axis >= 1:  # small-loop(the array's trailing axes, at most seven)
                    var extent = Int(w[6 + axis])
                    at += (rest % extent) * Int(w[14 + axis])
                    rest //= extent
                    axis -= 1
                _put_back(row_src + j * item, at, item, part, swap)

    host_parallelize(_rows, tasks)


def _c_dense(rank: Int, words: _WordsP, item: Int) -> Bool:
    """Every element at its C-order place (python_capi `_contiguity` 'C', extended to any rank: an axis of extent 1
    may have any stride)."""
    var expect = item
    var axis = rank - 1
    while axis >= 0:  # small-loop(the array's axes)
        var extent = Int(words[6 + axis])
        if extent > 1 and Int(words[14 + axis]) != expect:
            return False
        expect *= extent
        axis -= 1
    return True


def _f_dense(words: _WordsP, item: Int) -> Bool:
    """A rank-2 array in Fortran order (python_capi `_contiguity` 'F')."""
    var rows = Int(words[6])
    var cols = Int(words[7])
    return (rows <= 1 or Int(words[14]) == item) and (cols <= 1 or Int(words[15]) == rows * item)


@always_inline
def _na_one(src: Int, swap: Bool, to_f32: Bool, dst: Int, wide: Bool):
    """One int32 element with R's NA (INT32_MIN) into a float32 or float64 element: NaN for NA, else its value
    (exact in float64; correctly rounded once in float32, as int32 -> float64 -> float32 rounded it). `wide`: an int64
    element whose INT64_MIN is NA (bit64::integer64), rounded once to the float target."""
    if wide:
        var w = bitcast[DType.int64](_load(src, 8, swap))
        var is_na = w == _INT64_NA
        if to_f32:
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)[] = (
                bitcast[DType.float32](UInt32(0x7FC00000)) if is_na else w.cast[DType.float32]()
            )
        else:
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[] = (
                bitcast[DType.float64](UInt64(0x7FF8000000000000)) if is_na else w.cast[DType.float64]()
            )
        return
    var v = bitcast[DType.int32](UInt32(_load(src, 4, swap) & UInt64(0xFFFFFFFF)))
    if to_f32:
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)[] = (
            bitcast[DType.float32](UInt32(0x7FC00000)) if v == _INT_NA else v.cast[DType.float32]()
        )
    else:
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)[] = (
            bitcast[DType.float64](UInt64(0x7FF8000000000000)) if v == _INT_NA else v.cast[DType.float64]()
        )


def _first_int_na(desc: Int, data: Int, rank: Int, swap: Bool, outer: Int, inner: Int, wide: Bool) -> Int:
    """The C-order index of the first INT32_MIN (R's NA_integer_ / NA) of an ADMIT_STRIDED_INT_NA array, -1 when it
    holds none (lane w64-r-int-arrays). One read of each element, nothing written: row tasks over the host's cores, as
    `_admit_int_na`, each task stopping at its first NA (its slot; the lowest task with one holds the first). Once per
    such array per call, only where the argument reads integers (`admission_array`)."""
    var total = outer * inner
    if total <= 0:
        return -1
    var words = _WordsP(unsafe_from_address=desc)
    var s0 = Int(words[14]) if rank >= 1 else 0
    var s1 = Int(words[15]) if rank >= 2 else 0
    var tasks = host_predict_task_count_work(outer, total * 4)
    var chunk = host_predict_chunk(outer, tasks)
    var first = List[Int](length=max(tasks, 1), fill=-1)  # one slot a task (a handful), never one an element
    var first_at = Int(first.unsafe_ptr())

    def _na_scan(t: Int) {imm desc, imm data, imm rank, imm swap, imm outer, imm inner, imm s0, imm s1, imm chunk, imm first_at, imm wide}:
        var w = _WordsP(unsafe_from_address=desc)
        var slot = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=first_at + t * 8)
        for r in range(t * chunk, min((t + 1) * chunk, outer)):  # native input marshaling: this task's rows
            var base = data + r * s0
            for j in range(inner):  # native input marshaling: one row's elements
                var at = base + j * s1
                if rank > 2:
                    var rest = j
                    at = base
                    var axis = rank - 1
                    while axis >= 1:  # small-loop(the array's trailing axes, at most seven)
                        var extent = Int(w[6 + axis])
                        at += (rest % extent) * Int(w[14 + axis])
                        rest //= extent
                        axis -= 1
                var na = (bitcast[DType.int64](_load(at, 8, swap)) == _INT64_NA) if wide else (
                    bitcast[DType.int32](UInt32(_load(at, 4, swap) & UInt64(0xFFFFFFFF))) == _INT_NA)
                if na:
                    slot[] = r * inner + j
                    return

    host_parallelize(_na_scan, tasks)
    for t in range(len(first)):  # small-loop(the task slots, once per scanned array)
        if first[t] >= 0:
            return first[t]
    return -1


def _admit_int_na(desc: Int, data: Int, rank: Int, source: Int, swap: Bool, accept: Int, final_f32: Bool, outer: Int,
                  inner: Int, arg: String, mut held: List[UInt64]) raises -> AdmittedArray:
    """An array described with ADMIT_STRIDED_INT_NA (module note, word 4): int32 elements, INT32_MIN missing (R's
    integer and logical NA), converted ONCE, C order, into the argument's float dtype (float32 for a member X that is
    cast next, else float64 where taken), NA as NaN. Row tasks over the host's cores, as `_convert`. A caller without
    the flag never reaches this (one bit test per admitted array); R's adapter no longer makes a double copy first."""
    if source != MEMBER_I32 and source != MEMBER_BOOL32 and source != MEMBER_I64:  # (R's logical: the same storage)
        raise Error("TypeError: " + arg + ": MOJOLEARN_STRIDED_INT_NA describes int32 or int64 elements; the array "
            + "holds " + admission_dtype_name(source) + " values")
    var wide = source == MEMBER_I64  # (bit64::integer64: INT64_MIN is NA)
    var target = -1
    if _takes(accept, MEMBER_F32) and (final_f32 or not _takes(accept, MEMBER_F64)):
        target = MEMBER_F32
    elif _takes(accept, MEMBER_F64):
        target = MEMBER_F64
    else:
        raise Error("TypeError: " + arg + " holds integers with NA (MOJOLEARN_STRIDED_INT_NA): the core takes them "
            + "only where it takes real numbers, NA as NaN")
    var to_f32 = target == MEMBER_F32
    var width = 4 if to_f32 else 8
    var total = outer * inner
    held = List[UInt64](unsafe_uninit_length=max(1, (total * width + 7) // 8))
    var dst = Int(held.unsafe_ptr())
    if total > 0:
        # parallel: the first axis's rows across host cores (R's as.double copy was one serial pass)
        var words = _WordsP(unsafe_from_address=desc)
        var s0 = Int(words[14]) if rank >= 1 else 0
        var s1 = Int(words[15]) if rank >= 2 else 0
        var tasks = host_predict_task_count_work(outer, total * 4)
        var chunk = host_predict_chunk(outer, tasks)

        def _na_rows(t: Int) {imm desc, imm data, imm rank, imm swap, imm to_f32, imm width, imm outer, imm inner, imm dst, imm s0, imm s1, imm chunk, imm wide}:
            var w = _WordsP(unsafe_from_address=desc)
            for r in range(t * chunk, min((t + 1) * chunk, outer)):  # native input marshaling: this task's rows
                var base = data + r * s0
                var row_dst = dst + r * inner * width
                if rank <= 2:
                    for c in range(inner):  # native input marshaling: one row's elements
                        _na_one(base + c * s1, swap, to_f32, row_dst + c * width, wide)
                    continue
                for j in range(inner):  # native input marshaling: one row's elements of a rank-3+ array
                    var rest = j
                    var at = base
                    var axis = rank - 1
                    while axis >= 1:  # small-loop(the array's trailing axes, at most seven)
                        var extent = Int(w[6 + axis])
                        at += (rest % extent) * Int(w[14 + axis])
                        rest //= extent
                        axis -= 1
                    _na_one(at, swap, to_f32, row_dst + j * width, wide)

        host_parallelize(_na_rows, tasks)
    return AdmittedArray(dst, outer, inner, target, rank, True)


def _admit_imag_plane(desc: Int, data: Int, rank: Int, source: Int, swap: Bool, accept: Int, outer: Int, inner: Int,
                      arg: String, mut held: List[UInt64]) raises -> AdmittedArray:
    """A COMPLEX array described with ADMIT_STRIDED_IMAG_PLANE (module note, word 4; lane core-forms, B7; was MATLAB's
    `ml_complex_pairs`, an interleave copy per call in the gateway): dtype C64 (float32 planes) or C128 (float64
    planes), `data` the real plane, word 5 (`count`) the imaginary plane's address (0: every imaginary part 0), the
    byte strides those of ONE part. Read once into interleaved (re, im) pairs in C order, in the complex dtype the
    argument takes (its own, else the other width); an argument that takes no complex data is refused in scikit-learn's
    words, as an interleaved one is. Row tasks over the host's cores."""
    if source != MEMBER_C64 and source != MEMBER_C128:
        raise Error("TypeError: " + arg + ": MOJOLEARN_STRIDED_IMAG_PLANE describes a complex array (C64 / C128) as two "
            + "planes; the array holds " + admission_dtype_name(source) + " values")
    if swap:
        raise Error("TypeError: " + arg + ": a complex array given as two planes is read in this machine's byte order")
    var target = -1
    if _takes(accept, source):
        target = source
    elif _takes(accept, MEMBER_C128):
        target = MEMBER_C128
    elif _takes(accept, MEMBER_C64):
        target = MEMBER_C64
    else:
        raise Error("ValueError: Complex data not supported: " + arg + " holds " + admission_dtype_name(source)
            + " values: the core takes real numbers")
    var in_f32 = source == MEMBER_C64
    var out_f32 = target == MEMBER_C64
    var width = 8 if out_f32 else 16  # one (re, im) pair
    var total = outer * inner
    var words = _WordsP(unsafe_from_address=desc)
    var imag = Int(words[5])
    held = List[UInt64](unsafe_uninit_length=max(1, (total * width + 7) // 8))
    var dst = Int(held.unsafe_ptr())
    if total > 0:
        var tasks = host_predict_task_count_work(outer, total * width)
        var chunk = host_predict_chunk(outer, tasks)

        def _plane_rows(t: Int) {imm desc, imm data, imm imag, imm rank, imm in_f32, imm out_f32, imm width, imm outer,
                                 imm inner, imm dst, imm chunk}:
            var w = _WordsP(unsafe_from_address=desc)
            for r in range(t * chunk, min((t + 1) * chunk, outer)):  # native input marshaling: this task's rows
                for j in range(inner):  # native input marshaling: one row's elements
                    var rest = j
                    var off = r * Int(w[14]) if rank >= 1 else 0
                    var axis = rank - 1
                    while axis >= 1:  # small-loop(the array's trailing axes, at most seven)
                        var extent = Int(w[6 + axis])
                        off += (rest % extent) * Int(w[14 + axis])
                        rest //= extent
                        axis -= 1
                    var re: Float64
                    var im = 0.0
                    if in_f32:
                        re = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=data + off)[])
                        if imag != 0:
                            im = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=imag + off)[])
                    else:
                        re = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=data + off)[]
                        if imag != 0:
                            im = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=imag + off)[]
                    var at = dst + (r * inner + j) * width
                    if out_f32:
                        var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)
                        p[0] = Float32(re)
                        p[1] = Float32(im)
                    else:
                        var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
                        p[0] = re
                        p[1] = im

        host_parallelize(_plane_rows, tasks)
    return AdmittedArray(dst, outer, inner, target, rank, True)


def admission_array(desc: Int, accept: Int, ndims: Int, arg: String, integer_to: Bool, final_f32: Bool,
                    mut held: List[UInt64], values_in: Bool = True) raises -> AdmittedArray:
    """The array the `mojolearn_strided` descriptor at `desc` describes, admitted for argument `arg` (module note:
    THE RULE): by pointer when the argument takes it as it is, else converted ONCE into `held` (sized here; the caller
    names `held` again after the last read of the answer's address). `accept`: bit 1 << MOJOLEARN_DTYPE_* of the
    dtypes the argument takes as given; `ndims`: bit 1 << rank of its ranks; `integer_to`: integer data goes to int64
    where taken (python_capi's `integer_to`); `final_f32`: the caller casts the answer to float32 next (a member X),
    so a conversion that would write float64 writes float32. `values_in` (lane w682c, THE WRITE-BACK): False for an
    array the call writes whole and never reads (an "overwrite" in-place array: nn.init's tensor): a copy is sized
    and no element is converted into it (an uninitialised np.empty's words are never read); one Bool test per
    converted array, none for an array taken by pointer."""
    if desc == 0:
        raise Error("ValueError: " + arg + ": the array descriptor is NULL")
    var words = _WordsP(unsafe_from_address=desc)
    var data = Int(words[0])
    var source = Int(words[1])
    var rank = Int(words[2])
    var unit = Int(words[3])
    var swap = (Int(words[4]) & ADMIT_STRIDED_SWAP) != 0
    var rata_die = (Int(words[4]) & ADMIT_STRIDED_EPOCH_RATA_DIE) != 0
    var count = Int(words[5])
    if rank < 0 or rank > 8:
        raise Error("ValueError: " + arg + ": an array of rank " + String(rank) + " (the core takes 0 .. 8)")
    # 1. the rank (python_capi `_to_numpy`'s first check)
    admission_rank_check(arg, rank, ndims)
    var item = admission_item_bytes(source)
    var kind = _kind(source)
    if item == 0 or kind < 0:
        raise Error("TypeError: " + arg + " holds " + admission_dtype_name(source, unit, count)
            + " values: the core takes real numbers")
    # lane adapters-cost round 2: the Rata Die epoch's shift, resolved once per array; the flag on anything but int64
    # date-time ticks is refused here, before any by-pointer answer could ignore it
    var shift = admission_epoch_shift_ticks(source, unit, count, arg) if rata_die else Int64(0)
    var outer = Int(words[6]) if rank >= 1 else 1
    if outer < 0:
        raise Error("ValueError: " + arg + ": a negative extent")
    # lane w461 (safe input): every extent is tested before it joins the product (two negative extents made a positive
    # one before) and the product, then its bytes at the widest element (16: a complex128), cannot wrap: every count,
    # offset and buffer size below (`_c_dense`, the conversions' `held`, `r * inner * width`) is at most that. Once per
    # array, the same small loop over the axes as before
    var inner = 1
    for axis in range(1, rank):  # small-loop(the trailing axes)
        var extent = Int(words[6 + axis])
        if extent < 0:
            raise Error("ValueError: " + arg + ": a negative extent")
        inner = checked_mul(inner, extent, "an array's extents")
    var rows = outer
    var cols = inner
    var elements = checked_mul(outer, inner, "an array's extents")
    _ = checked_mul(elements, 16, "an array's byte count")
    if data == 0 and elements > 0:
        # (a NULL with a non-zero count: was read, or taken by pointer and read by the member)
        raise Error("ValueError: " + arg + ": the array's data is NULL with " + String(elements) + " elements")
    # lane old-python-core r3 NA: int32 with R's NA (word 4's ADMIT_STRIDED_INT_NA) is never taken by pointer (its NA
    # would read as INT32_MIN): one conversion to the argument's float dtype, NA as NaN
    var forced_target = -1  # (audit w64a-admission: R's logical, the dtype the bool kind is converted into)
    if (Int(words[4]) & ADMIT_STRIDED_INT_NA) != 0:
        if source != MEMBER_I32 and source != MEMBER_BOOL32 and source != MEMBER_I64:
            raise Error("TypeError: " + arg + ": MOJOLEARN_STRIDED_INT_NA describes int32 elements (R's integer), "
                + "bool32 ones (R's logical) or int64 ones (bit64::integer64); the array holds "
                + admission_dtype_name(source) + " values")
        # lane w64-r-int-arrays (wave54 C2; box job cpc1-0006: conv_a.p3lm2_refusals "Byte-LM ids must be a int32 array",
        # py110 / py111's jaccard fit "got an array of kind 'f'"): an argument that reads the integers THEMSELVES (not
        # the member X the door casts to float32 next: `final_f32`) gets them as any caller's int32 array when the
        # array holds no NA: one read-only scan (`_first_int_na`, row tasks), then the rule below (by pointer where
        # int32 is taken, else converted once). R's logical (BOOL32) goes as one-byte bools wherever the argument takes
        # bool words (the fingerprint metrics' X too, whose MinMax counts read bools as 0 / 1), else by the bool rule
        # below. An NA is NaN where the argument takes floats (as before), refused in words naming the argument
        # where it takes whole numbers only. A float32-cast member X of any other kind keeps the one conversion with NA
        # as NaN and pays no scan.
        # audit w64a-admission: an argument that takes floats only (sample weights, a float function array) reads no
        # integers whatever the array holds: it keeps the ONE conversion with NA as NaN and pays no scan (was the scan
        # plus `_convert` below, two passes for the same float answer). Integers are read where int32 (or the logical
        # as given) is taken, or where the one conversion target is an integer dtype (`admission_target_dtype`).
        # R's logical follows numpy's BOOL rule, as a Python bool array does: bools where bools are taken, else the
        # target `admission_target_dtype` gives the bool kind (float64 where floats are taken, as the one conversion
        # with NA as NaN writes; an integer dtype only where no float is taken); never the int32 it is stored as where
        # int32 and floats are both taken (a Python bool X given as it is becomes float64 there)
        var reads_whole = source == MEMBER_BOOL32 and _takes(accept, ADMIT_DTYPE_BOOL)
        var whole_to = -1
        if not final_f32 and not reads_whole:
            whole_to = admission_target_dtype(CAST_KIND_BOOL if source == MEMBER_BOOL32 else CAST_KIND_SIGNED,
                                              accept, integer_to)
            var whole_target = (whole_to != MEMBER_F32 and whole_to != MEMBER_F64 and whole_to != MEMBER_C64
                                and whole_to != MEMBER_C128)
            if source == MEMBER_BOOL32:
                reads_whole = _takes(accept, MEMBER_BOOL32) or whole_target
            else:
                reads_whole = _takes(accept, source) or whole_target  # (I32, or bit64's I64)
        if reads_whole:
            var na = _first_int_na(desc, data, rank, swap, outer, inner, source == MEMBER_I64)
            if na >= 0:
                if not _takes(accept, MEMBER_F32) and not _takes(accept, MEMBER_F64):
                    raise Error("ValueError: " + arg + " holds NA (a missing integer) at element " + String(na + 1)
                        + ", and " + arg + " takes whole numbers only: remove or replace the missing values")
                return _admit_int_na(desc, data, rank, source, swap, accept, final_f32, outer, inner, arg, held)
            if source == MEMBER_BOOL32 and not _takes(accept, MEMBER_BOOL32):
                if _takes(accept, ADMIT_DTYPE_BOOL):
                    forced_target = ADMIT_DTYPE_BOOL  # one byte a value, written by the conversion below
                else:
                    # the bool kind's integer target (`whole_to`; an integer dtype here, else no scan ran), read from
                    # the int32 0 / 1 R stores: by pointer only when that target is int32
                    source = MEMBER_I32
                    forced_target = whole_to
        else:
            return _admit_int_na(desc, data, rank, source, swap, accept, final_f32, outer, inner, arg, held)
    # lane core-forms (B7): a complex array given as TWO PLANES (MATLAB / Octave's split complex) is never taken by
    # pointer: its pairs are read from the two planes once, C order. One bit test per admitted array
    if (Int(words[4]) & ADMIT_STRIDED_IMAG_PLANE) != 0:
        return _admit_imag_plane(desc, data, rank, source, swap, accept, outer, inner, arg, held)
    # 2. by pointer: a dtype the argument takes, laid out as the core reads it
    if _takes(accept, source) and not swap and not rata_die and (forced_target < 0 or forced_target == source):
        if _c_dense(rank, words, item):
            return AdmittedArray(data, rows, cols, source, rank, False)
        if rank == 2 and _f_dense(words, item):
            return AdmittedArray(data, rows, cols, source | ADMIT_LAYOUT_COLUMN_MAJOR, rank, False)
    # 3. / 4. what the argument cannot take at all
    var complex_ok = _takes(accept, MEMBER_C64) or _takes(accept, MEMBER_C128)
    var target = -1
    if kind == _KIND_DURATION and not _takes(accept, source):
        # lane w8-core: a duration is taken only as given, in its unit (no nanosecond or real-number form of it)
        raise Error("TypeError: " + arg + " holds " + admission_dtype_name(source, unit, count)
            + " values: the core takes " + (String("real or complex") if complex_ok else String("real")) + " numbers")
    elif kind == _KIND_TIME and _takes(accept, source):
        target = source  # lane w8-core: int64 ticks kept in their unit (a strided or swapped array laid out in C order)
    elif kind == _KIND_TIME:
        if not _takes(accept, MEMBER_DATETIME_NS):
            raise Error("TypeError: " + arg + " holds " + admission_dtype_name(source, unit, count)
                + " values: the core takes " + (String("real or complex") if complex_ok else String("real")) + " numbers")
        target = MEMBER_DATETIME_NS
    elif kind == _KIND_COMPLEX and not complex_ok:
        # audit deleted-doors-audit (table re-read G3a rows 2, 8, 9, 10): scikit-learn's check_array class and lead
        # words ("ValueError: Complex data not supported"), as the deleted doors raised them (old
        # core/admitted_f32_plan.mojo:142 / :166 through py_error_raise's ValueError); was a TypeError
        raise Error("ValueError: Complex data not supported: " + arg + " holds "
            + admission_dtype_name(source, unit, count) + " values: the core takes real numbers")
    elif _takes(accept, source):
        target = source  # its own dtype, laid out in C order (numpy's ascontiguousarray(arr, dtype=native))
    else:
        # 5. the one dtype it is converted into
        target = admission_target_dtype(kind, accept, integer_to)
        if final_f32 and target == MEMBER_F64 and _takes(accept, MEMBER_F32) and kind != _KIND_COMPLEX:
            target = MEMBER_F32
    if forced_target >= 0:
        # lane w64-r-int-arrays: R's logical (no NA) as one-byte bools, 0 / 1, where bools are taken; audit
        # w64a-admission: else the bool kind's integer target (`whole_to`), as a Python bool array is converted
        target = forced_target
    if rows * cols == 0 and (source == MEMBER_F64 or source == MEMBER_F32) and not _takes(accept, target):
        # an empty list is float64 (NumPy's dtype of []): with no value to convert it is an empty array of the first
        # dtype the argument takes (Tokenizer.decode([]) is the empty text)
        for code in range(16):  # small-loop(the dtype table, once per such array)
            if _takes(accept, code) and code != MEMBER_DATETIME_NS:
                target = code
                break
    # 6. a converted value the argument still does not take (python_capi's "takes ... here" words)
    if not _takes(accept, target):
        var takes = String("")
        for code in range(16):  # small-loop(the dtype table, once per refusal)
            if _takes(accept, code) and code != MEMBER_DATETIME_NS:
                if takes.byte_length() > 0:
                    takes += " / "
                takes += _typestr(code)
        raise Error("TypeError: " + arg + " holds " + admission_dtype_name(source, unit, count)
            + " values: the core takes " + takes + " here")
    var width = admission_item_bytes(target)
    var total = rows * cols
    # lane core-asks (AC-2): a float64 date-time's tick, resolved once per array (its unit refused here in words)
    var per = admission_datetime_f64_unit_ns(unit, count, arg) if source == ADMIT_DTYPE_DATETIME_F64 else Int64(0)
    held = List[UInt64](unsafe_uninit_length=max(1, (total * width + 7) // 8))
    var dst = Int(held.unsafe_ptr())
    if total > 0 and values_in:
        _convert(desc, data, rank, source, target, swap, unit, count, outer, inner, dst, per, shift, arg)
    return AdmittedArray(dst, rows, cols, target, rank, True)


def admission_accept_of_function_dtypes(bits: Int) -> Int:
    """A function array's MOJOLEARN_FUNCTION_DTYPE_* bits (capi/mojolearn_core.h; core/function_call.mojo) as this
    module's `accept` mask (bit 1 << MOJOLEARN_DTYPE_*); 0 bits (an array of no stated dtypes) the four core reals,
    as the adapters read it. Once per array per call."""
    if bits == 0:
        return ADMIT_ACCEPT_CORE_REALS
    var accept = 0
    if (bits & 1) != 0:
        accept |= 1 << MEMBER_F32
    if (bits & 2) != 0:
        accept |= 1 << MEMBER_F64
    if (bits & 4) != 0:
        accept |= 1 << MEMBER_I32
    if (bits & 8) != 0:
        accept |= 1 << MEMBER_I64
    if (bits & 16) != 0:
        accept |= 1 << MEMBER_U8
    if (bits & 128) != 0:
        accept |= 1 << MEMBER_BF16
    if (bits & 512) != 0:
        accept |= 1 << MEMBER_U32
    if (bits & 1024) != 0:
        accept |= 1 << MEMBER_I8
    if (bits & 2048) != 0:
        accept |= 1 << MEMBER_C64
    if (bits & 4096) != 0:
        accept |= 1 << MEMBER_C128
    if (bits & 8192) != 0:
        accept |= 1 << ADMIT_DTYPE_F16
    # audit doors-data I: int16 / uint16 / uint64 (1 << 14 .. 1 << 16) and bool (1 << 17) where an array lists them
    if (bits & 16384) != 0:
        accept |= 1 << ADMIT_DTYPE_I16
    if (bits & 32768) != 0:
        accept |= 1 << ADMIT_DTYPE_U16
    if (bits & 65536) != 0:
        accept |= 1 << ADMIT_DTYPE_U64
    if (bits & 131072) != 0:
        accept |= 1 << ADMIT_DTYPE_BOOL
    return accept



def admission_dst_described(desc: Int, what: String, mut rows: Int, mut cols: Int) raises -> Int:
    """A dst given as a WRITABLE `mojolearn_strided` descriptor (lane core12; moved here from the C root's
    `_dst_described` by lane w461a so a native check can ask it): rank 0, 1 or 2, in native byte order, laid out C-dense
    (a size-1 axis of any stride) or, for a matrix, F-dense; its extents into `rows` and `cols`, and the dst's word
    answered (the descriptor's dtype, with ADMIT_LAYOUT_COLUMN_MAJOR when F-dense). Any other layout, a negative extent,
    a count or byte size that wraps, and a NULL with elements are refused in words before anything is written. Once per
    described dst."""
    var w = _WordsP(unsafe_from_address=desc)
    var data = Int(w[0])
    var dtype = Int(w[1])
    var rank = Int(w[2])
    var item = admission_item_bytes(dtype)
    if rank < 0 or rank > 2 or item == 0 or Int(w[4]) != 0:
        raise Error("ValueError: mojolearn core C API: " + what + " is a described array of rank " + String(rank)
            + " and dtype " + String(dtype) + " (flags " + String(Int(w[4])) + "): a dst is rank 0, 1 or 2 of a "
            + "MOJOLEARN_DTYPE_* in native byte order")
    rows = Int(w[6]) if rank >= 1 else 1
    cols = Int(w[7]) if rank == 2 else 1
    if rows < 0 or cols < 0:
        raise Error("ValueError: mojolearn core C API: " + what + " has a negative extent")
    # lane w461 (safe input): the elements and bytes the core writes cannot wrap (a wrapped product passed the NULL
    # test below and sized the write). Proven before the layout compares below, whose `cols * item` and `rows * item`
    # are then at most this product
    var elements = checked_mul(rows, cols, "a dst's extents")
    _ = checked_mul(elements, item, "a dst's byte count")
    var s0 = Int(w[14])
    var s1 = Int(w[15])
    var c_dense = (rank == 0) or (rank == 1 and (rows <= 1 or s0 == item)) or (
        rank == 2 and (cols <= 1 or s1 == item) and (rows <= 1 or s0 == cols * item))
    var f_dense = rank == 2 and (rows <= 1 or s0 == item) and (cols <= 1 or s1 == rows * item)
    if not c_dense and not f_dense:
        raise Error("ValueError: mojolearn core C API: " + what + " is a strided view the core does not write "
            + "through: give a C- or Fortran-contiguous array")
    if data == 0 and elements > 0:
        raise Error("ValueError: mojolearn core C API: " + what + " is NULL with " + String(elements) + " elements")
    return dtype if c_dense else (dtype | ADMIT_LAYOUT_COLUMN_MAJOR)
