# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DTYPE WORDS OF THE MEMBER ABI, WITH NO IMPORT (moved unchanged out of core/member_abi.mojo, 2026-12-14): the
element dtype codes (MOJOLEARN_DTYPE_<N> == MEMBER_<N>), the dtype part of a dtype word, the bytes of one element and
the zero-width columns word. A module that only needs these words (core/result_array.mojo, core/result_store.mojo,
core/member_convert.mojo, the forms test's stand-in library) imports this leaf and compiles none of the member ABI's
plan, route and family tables. core/member_abi.mojo imports every name back, so its importers find them where they
were. Comptime words and one function: no state, no cost on any path.
"""

#: parity-api (2026-12-09; capi MOJOLEARN_COLS_ZERO_WIDTH, an addition under the unreleased ABI 15): an OUTPUTS answer
#: of ZERO columns (`call.out_cols`): the output is rows x 0, scikit-learn's (n, 0) (LinearDiscriminantAnalysis.transform
#: of a fit whose projection has rank 0). 0 stays "this member does not size it" (MemberCall.out_cols' default), so a
#: member that sizes nothing is still refused in words, never read as an empty result; a member writes nothing into a
#: zero-width output. The door keeps it as a RESULT field of rank 2, rows x 0 (core/result_store.mojo ResultArray
#: `is_zero_width`).
comptime MEMBER_COLS_ZERO_WIDTH = -2

#: 2026-12-15: an OUTPUTS answer of ZERO ROWS for a family query that says its own rows (`call.dst.rows`): the output
#: is 0 x out_cols, an empty field (KernelDensity.sample(n_samples=0): scikit-learn answers (0, n_features)). 0 stays
#: "this member does not say its rows" (MemberMatrix.rows' default), so a member that sizes nothing is still refused in
#: words. The door (core/member_host_door.mojo `member_host_call_result`) runs the call on a 0-row dst, which the member
#: writes nothing into, and keeps a 0-row RESULT field.
comptime MEMBER_ROWS_EMPTY = -2

#: Element types of a `MemberMatrix`.
comptime MEMBER_F32 = 0
comptime MEMBER_F64 = 1
comptime MEMBER_I32 = 2
comptime MEMBER_I64 = 3
comptime MEMBER_U8 = 4   # appended (lane typed-core-L1 wave 4c): only with MEMBER_EXPORT_BYTES
# ---- THE ONE DTYPE TABLE (audit-p3-n-prophet; audit-p3-f3a D1; lane W2-CORE): MOJOLEARN_DTYPE_<N> == MEMBER_<N>. 5 is
# TEXT (core/member_schema_types.mojo SCHEMA_DTYPE_TEXT), 6 / 7 float16 / bfloat16 bits, 8 reserved (never assigned:
# sparse input is the layout bit MEMBER_LAYOUT_SPARSE 1024). Taken as given or written by the members and entries that
# name them; the core's casts and conversions read U8 / U32 / I8 sources (core/member_convert.mojo), never BF16.
comptime MEMBER_BF16 = 7          # bfloat16 bits (Python's uint16 buffers): taken as given, never cast
comptime MEMBER_U32 = 9           # uint32 (chem's counts: audit-p3-f6b SN-U32)
comptime MEMBER_I8 = 10           # int8 codes (lowbit: audit-p3-f3a N1)
comptime MEMBER_C64 = 11          # complex64: interleaved float32 (re, im) pairs; extents count elements (audit-p3-f3b SN4)
comptime MEMBER_C128 = 12         # complex128: interleaved float64 pairs (cast once to C64 where a function computes float32)
comptime MEMBER_ESTIMATOR = 13    # an attribute answer that is a state handle (audit-p3-e1d): no element bytes
comptime MEMBER_NONE = 14         # Python's None as an attribute answer (audit-p3-n-rand N-1): rows 0, cols 0
comptime MEMBER_DATETIME_NS = 15  # int64 nanoseconds since 1970 (numpy datetime64[ns]): an X taken as given (MEMBER_X_AS_GIVEN) only; the ONE dtype table (audit-p3-n-prophet)
#: The dtype part of a dtype WORD (the bits above it: MEMBER_LAYOUT_COLUMN_MAJOR 256, the ARRAY_INOUT 512 and
#: MEMBER_LAYOUT_SPARSE 1024 layout bits)
comptime MEMBER_DTYPE_MASK = 255
# lane doors-data (D1, the deleted door gp_labels_native_door.mojo:246 kept a classifier's label dtype): the label
# dtypes a classifier's classes_ and predict answer in as the fit's y had them. The same numbers as capi
# MOJOLEARN_DTYPE_F16 6, _BOOL 16, _I16 17, _U16 18, _U64 19 (core/admission_array.mojo ADMIT_DTYPE_*): an output
# dst of these dtypes is written by the label decode and the one output converter (core/member_convert.mojo)
comptime MEMBER_F16 = 6
comptime MEMBER_BOOL = 16
comptime MEMBER_I16 = 17
comptime MEMBER_U16 = 18
comptime MEMBER_U64 = 19
#: lane thin4-core (D2, R's logical labels; capi/mojolearn_core.h MOJOLEARN_DTYPE_BOOL32 22, 20 / 21 being the
#: admission's DATETIME words): a 4-byte logical, 0 false and 1 true (R's LGLSXP storage; its NA, INT32_MIN, refused
#: as a label). Taken as labels (widened once to int64 0 / 1, as BOOL is) and as a regressor's targets (cast to
#: float32), and the dtype a classifier's classes_ and predict answer in after a fit on such labels
comptime MEMBER_BOOL32 = 22
#: lane w8-core (capi MOJOLEARN_DTYPE_DATETIME 20 / MOJOLEARN_DTYPE_TIMEDELTA 23): int64 ticks of a unit kept as given,
#: a date-time since 1970 (NaT INT64_MIN) or a duration; the unit travels beside the dtype (FunctionView.unit,
#: ResultArray.unit), never folded into it. Taken by a function array whose "dtypes" lists "DATETIME" (resample)
comptime MEMBER_DATETIME = 20
comptime MEMBER_TIMEDELTA = 23


@always_inline
def member_dtype_bytes(dtype: Int) -> Int:
    """The bytes of one element of a MEMBER dtype code (its layout bits ignored): U8 / I8 / TEXT / BOOL 1, F16 / BF16 /
    I16 / U16 2, F32 / I32 / U32 4, F64 / I64 / C64 / DATETIME_NS / U64 8, C128 16; 0 for one with no element bytes
    (ESTIMATOR, NONE, the reserved 8). Once per view per call."""
    var code = dtype & MEMBER_DTYPE_MASK
    if code == MEMBER_F32 or code == MEMBER_I32 or code == MEMBER_U32 or code == MEMBER_BOOL32:
        return 4
    if code == MEMBER_F64 or code == MEMBER_I64 or code == MEMBER_C64 or code == MEMBER_DATETIME_NS:
        return 8
    if code == MEMBER_U8 or code == MEMBER_I8 or code == 5:
        return 1
    if code == 6 or code == MEMBER_BF16:
        return 2
    if code == MEMBER_BOOL:
        return 1
    if code == MEMBER_I16 or code == MEMBER_U16:
        return 2
    if code == MEMBER_U64 or code == MEMBER_DATETIME or code == MEMBER_TIMEDELTA:
        return 8
    if code == MEMBER_C128:
        return 16
    return 0


def member_dtype_name(dtype: Int) -> String:
    """numpy's str(dtype) of a MEMBER dtype code (its layout bits ignored), for the words of a refusal: THE ONE NAME TABLE (lane
    w886: eight files held one each). bfloat16 bits are "bfloat16" (a caller that takes them as Python gives them, uint16
    buffers, says that itself), text "text"; "dtype code <n>" for a code with no name. Refusals only."""
    var code = dtype & MEMBER_DTYPE_MASK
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
    if code == 5:
        return "text"
    if code == MEMBER_F16:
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
    if code == MEMBER_DATETIME_NS:
        return "datetime64[ns]"
    if code == MEMBER_BOOL:
        return "bool"
    if code == MEMBER_I16:
        return "int16"
    if code == MEMBER_U16:
        return "uint16"
    if code == MEMBER_U64:
        return "uint64"
    if code == MEMBER_DATETIME:
        return "datetime64"
    if code == MEMBER_BOOL32:
        return "bool32 (4-byte logical)"
    if code == MEMBER_TIMEDELTA:
        return "timedelta64"
    return "dtype code " + String(code)


def member_dtype_npy(dtype: Int) -> String:
    """numpy's dtype.str of a MEMBER dtype code, the word an archive member and a digest carry: THE ONE WORD TABLE (lane w886:
    five files held one each); empty for a code the two formats have no word for. Once per member written or hashed."""
    var code = dtype & MEMBER_DTYPE_MASK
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
    if code == MEMBER_F16:
        return "<f2"
    if code == MEMBER_BF16:
        return "bf16"
    if code == MEMBER_U32:
        return "<u4"
    if code == MEMBER_I8:
        return "|i1"
    if code == MEMBER_C64:
        return "<c8"
    if code == MEMBER_C128:
        return "<c16"
    if code == MEMBER_DATETIME_NS:
        return "<M8[ns]"
    if code == MEMBER_BOOL:
        return "|b1"
    return ""
