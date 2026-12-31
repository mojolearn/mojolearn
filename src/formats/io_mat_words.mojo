# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NUMBERS OF THE .mat FORMAT, level 5 (MathWorks, MAT-File Format, the public description): the data types of an element, the
classes of an array and the flags, and which dtype of the library each is. Read by formats/io_mat_read.mojo and
io_mat_write.mojo. No state."""
from core.fn_entry_kit import FN_F32, FN_F64, FN_I32, FN_I64, FN_U32, FN_U8
from core.member_dtypes import MEMBER_BOOL, MEMBER_I16, MEMBER_I8, MEMBER_U16, MEMBER_U64

comptime MI_INT8 = 1
comptime MI_UINT8 = 2
comptime MI_INT16 = 3
comptime MI_UINT16 = 4
comptime MI_INT32 = 5
comptime MI_UINT32 = 6
comptime MI_SINGLE = 7
comptime MI_DOUBLE = 9
comptime MI_INT64 = 12
comptime MI_UINT64 = 13
comptime MI_MATRIX = 14
comptime MI_COMPRESSED = 15
comptime MI_UTF8 = 16
comptime MI_UTF16 = 17
comptime MI_UTF32 = 18

comptime MX_CELL = 1
comptime MX_STRUCT = 2
comptime MX_OBJECT = 3
comptime MX_CHAR = 4
comptime MX_SPARSE = 5
comptime MX_DOUBLE = 6
comptime MX_SINGLE = 7
comptime MX_INT8 = 8
comptime MX_UINT8 = 9
comptime MX_INT16 = 10
comptime MX_UINT16 = 11
comptime MX_INT32 = 12
comptime MX_UINT32 = 13
comptime MX_INT64 = 14
comptime MX_UINT64 = 15

#: the flags of an array, in the second byte of its first word
comptime MX_LOGICAL = 0x02
comptime MX_GLOBAL = 0x04
comptime MX_COMPLEX = 0x08

comptime MAT_HEADER_TEXT = 116
comptime MAT_HEADER = 128


def mi_dtype(kind: Int) -> Int:
    """The dtype of an element's data type; -1 for one that holds no numbers."""
    if kind == MI_DOUBLE:
        return FN_F64
    if kind == MI_SINGLE:
        return FN_F32
    if kind == MI_INT8:
        return MEMBER_I8
    if kind == MI_UINT8:
        return FN_U8
    if kind == MI_INT16:
        return MEMBER_I16
    if kind == MI_UINT16:
        return MEMBER_U16
    if kind == MI_INT32:
        return FN_I32
    if kind == MI_UINT32:
        return FN_U32
    if kind == MI_INT64:
        return FN_I64
    return MEMBER_U64 if kind == MI_UINT64 else -1


def mx_mi(array_class: Int) -> Int:
    """The data type whose numbers a numeric class has; 0 for the other classes."""
    if array_class == MX_DOUBLE:
        return MI_DOUBLE
    if array_class == MX_SINGLE:
        return MI_SINGLE
    if array_class < MX_INT8 or array_class > MX_UINT64:
        return 0
    if array_class <= MX_UINT32:
        return array_class - MX_INT8 + MI_INT8
    return MI_INT64 if array_class == MX_INT64 else MI_UINT64


def dtype_class(dtype: Int) -> Int:
    """The numeric class of a dtype, or 0."""
    if dtype == MEMBER_BOOL:
        return MX_UINT8  # (with the logical flag)
    for array_class in range(MX_DOUBLE, MX_UINT64 + 1):  # small-loop(ten classes)
        if mi_dtype(mx_mi(array_class)) == dtype:
            return array_class
    return 0


def class_name(array_class: Int, flags: Int) -> String:
    """What whosmat calls a class."""
    if (flags & MX_LOGICAL) != 0:
        return "logical"
    var names = String("unknown,cell,struct,object,char,sparse,double,single,int8,uint8,int16,uint16,int32,uint32,int64,uint64,function,opaque")
    var parts = names.split(",")
    return String(parts[array_class if array_class > 0 and array_class < len(parts) else 0])
