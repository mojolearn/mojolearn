# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INTERCHANGE NATIVE CHECK (lane interchange, 2026-12-10; capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA
INTERFACE"): core/dlpack_in.mojo, core/interchange_out.mojo and the zero-copy reads of core/arrow_table_plan.mojo.

  dlpack host       a hand-built DLManagedTensor (float32 2 x 3, NULL strides, a byte offset) is described as the
                    strided descriptor of the same words a strided array of those values has, and the one admission
                    takes both BY POINTER at the same address and dtype: the same bits by construction
  dlpack strided    element strides become byte strides; a float64 view converted to float32 gives the bytes the same
                    strided descriptor gives
  dlpack device     a CUDA tensor is the device-array words (vendor 2, the ordinal, the dtype word); Metal and an unknown
                    device are refused; a versioned tensor of major 2 is refused; READ_ONLY answers not writable
  dlpack free       the deleter is called exactly once
  arrow in          one null-free float64 chunk given as a y is read in place (the buffer's own address); with a null it
                    is written (the null NaN); a fixed-size list "+w:3" is the rows x 3 strided matrix, by pointer;
                    (audit) an int64 / uint64 Arrow X column's float32 word is the strided X's of that dtype
  out, result       a RESULT field handed out as DLPack: the tensor's data IS the field's bytes; the handle stays
                    readable after the deleter; as Arrow: "+w:3" over the same bytes, child length rows x 3, both
                    releases leave the result readable; the handle's free and the exports' releases in either order
  out, device field (lane w683) a RESULT field that lives on the device goes out as DLPack over its device address
                    with its device type and id, C strides, writable; a host read and an Arrow export are refused; its
                    free callback runs once, whichever of the handle and the export goes last (made-up words, no device)
  out, lend         a lent array's release callback is called exactly once, after the last export goes; a lent
                    3 x 2 int32 matrix as Arrow is the fixed-size list Arrow C++'s import takes (parent "+w:2", one
                    validity buffer, one child; the child "i" named "item", nullable, two buffers over the lent
                    bytes, length 6), released once (the forms test's stand-in fills the same words)
  table keys        a table X column's category keys are the same through CELLS, numpy U and S FIXED_TEXT, a
                    Categorical's CODES (its categories in another order, as cells or Arrow text), Arrow string,
                    large_string, two chunks, a slice and a dictionary of text; an Arrow dictionary of NUMBERS (int64,
                    float64, uint8, boolean values; int8 and uint32 indices; nulls; offsets; two chunks) is the plain
                    number column it encodes, word for word, and keyed as it; an index outside its dictionary and a
                    temporal dictionary are refused in words; None, pandas.NA, code -1 and an Arrow null are
                    the one missing key; fixed-width text that spells numbers is those numbers and an "x" is refused
                    naming X[7][1]; an Arrow text column keeps "outside cat_features", a binary one is refused by its
                    type; an eval_set table is keyed as X and refused as "eval_set X"

Expected values from the definitions; hand-built words (no library, no framework), no fit, no device. Independent
units, run by TestSuite.
"""
from std.testing import TestSuite
from std.math import isnan
from checks.native_tests.testsuite_cases import require
from core.dlpack_in import dlpack_describe, dlpack_free, DLPACK_VERSIONED, DLPACK_LAYOUT_DEVICE
from core.interchange_out import (
    result_export_dlpack, result_export_arrow, lend_dlpack, lend_arrow, release_arrow_structs, OUT_DLPACK_VERSIONED,
    OUT_DLPACK_READ_ONLY,
)
from core.admission_array import admission_array, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, ADMIT_LAYOUT_STRIDED
from core.admission_array import ADMIT_STRIDED_READ_ONLY  # lane w701a
from core.arrow_table_plan import table_numeric_array, ARROW_TABLE_COLUMN_ARROW
from core.result_store import ResultArray, result_mint, result_at, result_field, result_release, result_copy
from core.result_store import result_device_field  # lane w683: a RESULT device field
from core.member_abi import MEMBER_F32, MEMBER_F64
# audit interchange: the integer table X words against each strided dtype's cast
from core.admission_table import table_admit
# the table X's category keys (old python_capi/tests/test_gbdt_categorical_inputs.py, in git history)
from core.admission_table import (
    table_refusal, TABLE_COLUMN_NUMBERS, TABLE_COLUMN_CELLS, TABLE_COLUMN_FIXED_TEXT, TABLE_COLUMN_ARROW,
    TABLE_COLUMN_CODES,
    TABLE_FIXED_UCS4, TABLE_CELL_TEXT, TABLE_CELL_NONE, TABLE_CELL_NA, TABLE_INFO_WORDS, TABLE_INFO_CATEGORICAL,
    TABLE_WHY_NOT_NUMBER,
    TABLE_WHY_TEXT_NOT_NUMBER, TABLE_WHY_ARROW_OUTSIDE, TABLE_WHERE_CELL,
)
from core.category_map import CATEGORY_KEY_MISSING
from core.member_abi import MEMBER_I8, MEMBER_I64
from core.classical_cast import classical_f32_bits
from core.cast_in import cast_f32_bits, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U16P = MutPointer[UInt16, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _Callback = def(Int) thin abi("C") -> NoneType


def _count_once(context: Int) abi("C") -> NoneType:
    """A deleter / release that counts its calls in the int64 word at `context` (a lend's) ..."""
    _I64P(unsafe_from_address=context)[] = _I64P(unsafe_from_address=context)[] + 1
    return None


def _dl_counting_deleter(managed: Int) abi("C") -> NoneType:
    """... and a DLManagedTensor's deleter that counts in the word its manager_ctx (@48) points at."""
    var counter = Int(_I64P(unsafe_from_address=managed + 48)[])
    _I64P(unsafe_from_address=counter)[] = _I64P(unsafe_from_address=counter)[] + 1
    return None


def _word_of(callback: _Callback) -> Int:
    var held = callback
    var code = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    return code


def _tensor(mut words: List[Int64], data: Int, device_type: Int, device_id: Int, rank: Int, code: Int, bits: Int,
            shape: Int, strides: Int, byte_offset: Int):
    """A DLManagedTensor (8 words) written into `words`: the DLTensor's fields at their dlpack.h offsets."""
    words = List[Int64](length=8, fill=Int64(0))
    var base = Int(words.unsafe_ptr())
    _I64P(unsafe_from_address=base)[] = Int64(data)
    _I32P(unsafe_from_address=base + 8)[] = Int32(device_type)
    _I32P(unsafe_from_address=base + 12)[] = Int32(device_id)
    _I32P(unsafe_from_address=base + 16)[] = Int32(rank)
    _U8P(unsafe_from_address=base + 20)[] = UInt8(code)
    _U8P(unsafe_from_address=base + 21)[] = UInt8(bits)
    _U16P(unsafe_from_address=base + 22)[] = UInt16(1)
    _I64P(unsafe_from_address=base + 24)[] = Int64(shape)
    _I64P(unsafe_from_address=base + 32)[] = Int64(strides)
    _U64P(unsafe_from_address=base + 40)[] = UInt64(byte_offset)


def test_a_host_tensor_is_the_strided_array_of_its_values() raises:
    var values: List[Float32] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 9.0]  # the last one past the byte offset's start
    var shape: List[Int64] = [2, 3]
    var managed = List[Int64]()
    _tensor(managed, Int(values.unsafe_ptr()), 1, 0, 2, 2, 32, Int(shape.unsafe_ptr()), 0, 0)
    var desc = List[Int64](length=22, fill=Int64(0))
    var info = List[Int64](length=4, fill=Int64(0))
    dlpack_describe(Int(managed.unsafe_ptr()), 0, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(info[0]) == ADMIT_LAYOUT_STRIDED and Int(info[1]) == 1 and Int(info[2]) == 2, "a host tensor: strided")
    require(Int(desc[0]) == Int(values.unsafe_ptr()) and Int(desc[1]) == MEMBER_F32 and Int(desc[2]) == 2,
            "its address, float32, rank 2")
    require(Int(desc[6]) == 2 and Int(desc[7]) == 3 and Int(desc[14]) == 12 and Int(desc[15]) == 4,
            "NULL strides: C order in bytes")
    # the same values described directly: the one admission takes both by pointer, at the same words
    var direct = List[Int64](length=22, fill=Int64(0))
    direct[0] = Int64(Int(values.unsafe_ptr()))
    direct[1] = Int64(MEMBER_F32)
    direct[2] = 2
    direct[6] = 2
    direct[7] = 3
    direct[14] = 12
    direct[15] = 4
    var held_a = List[UInt64]()
    var held_b = List[UInt64]()
    var a = admission_array(Int(desc.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, "X", False, True, held_a)
    var b = admission_array(Int(direct.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, "X", False, True, held_b)
    require(not a.copied and a.address == b.address and a.dtype == b.dtype and a.rows == 2 and a.cols == 3,
            "the DLPack tensor and the strided array: one by-pointer admission")
    # a byte offset moves the data word only
    _tensor(managed, Int(values.unsafe_ptr()), 1, 0, 1, 2, 32, Int(shape.unsafe_ptr()), 0, 4)
    dlpack_describe(Int(managed.unsafe_ptr()), 0, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    _ = info^
    require(Int(desc[0]) == Int(values.unsafe_ptr()) + 4, "the byte offset is added to the data word")
    _ = len(values)
    _ = len(shape)
    _ = len(managed)
    _ = len(direct)
    _ = len(held_a)
    _ = len(held_b)


def test_element_strides_become_byte_strides_and_convert_as_strided() raises:
    var values: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var shape: List[Int64] = [3]
    var strides: List[Int64] = [2]  # every other element
    var managed = List[Int64]()
    _tensor(managed, Int(values.unsafe_ptr()), 1, 0, 1, 2, 64, Int(shape.unsafe_ptr()), Int(strides.unsafe_ptr()), 0)
    var desc = List[Int64](length=22, fill=Int64(0))
    var info = List[Int64](length=4, fill=Int64(0))
    dlpack_describe(Int(managed.unsafe_ptr()), 0, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    _ = info^
    require(Int(desc[14]) == 16 and Int(desc[6]) == 3, "2 elements of 8 bytes: a 16-byte stride")
    var held = List[UInt64]()
    var a = admission_array(Int(desc.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, 2, "y", False, True, held)
    _ = desc^
    # the strided rule (core/admission_array.mojo step 2-5): a dtype the argument takes (float64 is a core real) is laid
    # out ONCE in C order in its own dtype (numpy's ascontiguousarray); `final_f32` narrows only a value that is
    # converted. Lane nf-rest, 2026-12-12: this case expected float32 words (cpc1-0083: "converted once to float32"),
    # which would also narrow a float64 attribute set from a strided array (capi set_attribute passes final_f32)
    var p = _F64P(unsafe_from_address=a.address)
    require(a.copied and (a.dtype & 255) == MEMBER_F64 and p[0] == 1.0 and p[1] == 3.0 and p[2] == 5.0,
            "laid out once in C order as float64 (every other element), the strided rule")
    _ = len(values)
    _ = len(shape)
    _ = len(strides)
    _ = len(managed)
    _ = len(held)


def test_device_tensors_and_refusals() raises:
    var values: List[Float32] = [1.0, 2.0]
    var shape: List[Int64] = [2]
    var managed = List[Int64]()
    var desc = List[Int64](length=22, fill=Int64(0))
    var info = List[Int64](length=4, fill=Int64(0))
    _tensor(managed, Int(values.unsafe_ptr()), 2, 1, 1, 2, 32, Int(shape.unsafe_ptr()), 0, 0)  # kDLCUDA, device 1
    dlpack_describe(Int(managed.unsafe_ptr()), 0, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(desc[3]) == 2 and Int(desc[4]) == 1 and Int(desc[5]) == 0, "CUDA, ordinal 1, writable")
    require(Int(info[0]) == (DLPACK_LAYOUT_DEVICE | MEMBER_F32), "the device array's dtype word")
    var refused = False
    _tensor(managed, Int(values.unsafe_ptr()), 8, 0, 1, 2, 32, Int(shape.unsafe_ptr()), 0, 0)  # kDLMetal
    try:
        dlpack_describe(Int(managed.unsafe_ptr()), 0, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    except:
        refused = True
    require(refused, "a Metal tensor is refused in words")
    refused = False
    _tensor(managed, Int(values.unsafe_ptr()), 1, 0, 1, 2, 8, Int(shape.unsafe_ptr()), 0, 0)  # float8: no word
    try:
        dlpack_describe(Int(managed.unsafe_ptr()), 0, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    except:
        refused = True
    require(refused, "an 8-bit float is refused in words")
    # versioned: major 2 refused; READ_ONLY not writable
    _tensor(managed, Int(values.unsafe_ptr()), 1, 0, 1, 2, 32, Int(shape.unsafe_ptr()), 0, 0)
    var versioned = List[Int64](length=12, fill=Int64(0))
    var vb = Int(versioned.unsafe_ptr())
    for w in range(6):  # small-loop(the DLTensor's six words)
        versioned[4 + w] = managed[w]
    _U32P(unsafe_from_address=vb)[] = UInt32(2)
    refused = False
    try:
        dlpack_describe(vb, DLPACK_VERSIONED, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    except:
        refused = True
    require(refused, "DLPack major version 2 is refused")
    _U32P(unsafe_from_address=vb)[] = UInt32(1)
    _U64P(unsafe_from_address=vb + 24)[] = UInt64(1)  # READ_ONLY
    dlpack_describe(vb, DLPACK_VERSIONED, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(info[1]) == 0 and Int(desc[0]) == Int(values.unsafe_ptr()), "a read-only versioned tensor")
    # lanes w701 / w701a: the read-only mark where a call that writes the tensor reads it: the strided flags of a host
    # tensor (word 4), word 5 of a device one (its word 4 is the ordinal)
    require(Int(desc[4]) == ADMIT_STRIDED_READ_ONLY, "a read-only host tensor carries its mark")
    _I32P(unsafe_from_address=vb + 32 + 8)[] = Int32(2)  # the same tensor on kDLCUDA, device 0
    dlpack_describe(vb, DLPACK_VERSIONED, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(desc[4]) == 0 and Int(desc[5]) == ADMIT_STRIDED_READ_ONLY, "a read-only device tensor carries its mark")
    _ = len(info)  # written through its address by every call above
    _ = len(values)
    _ = len(shape)
    _ = len(managed)
    _ = len(versioned)


def test_dlpack_free_calls_the_deleter_once() raises:
    var counter = List[Int64](length=1, fill=Int64(0))
    var managed = List[Int64](length=8, fill=Int64(0))
    var deleter: _Callback = _dl_counting_deleter
    managed[6] = Int64(Int(counter.unsafe_ptr()))  # manager_ctx
    managed[7] = Int64(_word_of(deleter))
    dlpack_free(Int(managed.unsafe_ptr()), 0)
    require(Int(counter[0]) == 1, "the deleter ran once")
    _ = len(managed)


def _arrow_table(mut words: List[Int64], mut pieces: List[Int64], array: Int, schema: Int, rows: Int, cols: Int) -> Int:
    pieces = List[Int64](length=12, fill=Int64(0))
    pieces[0] = Int64(ARROW_TABLE_COLUMN_ARROW)
    pieces[2] = Int64(rows)
    pieces[4] = Int64(array)
    pieces[5] = Int64(schema)
    words = List[Int64](length=6, fill=Int64(0))
    words[0] = Int64(rows)
    words[1] = Int64(cols)
    words[2] = 1
    words[3] = Int64(Int(pieces.unsafe_ptr()))
    return Int(words.unsafe_ptr())


def test_one_clean_arrow_chunk_is_read_in_place() raises:
    var values: List[Float64] = [1.0, 2.0, 4.0]
    var format: List[UInt8] = [103, 0]  # "g": float64
    var buffers: List[Int64] = [0, Int64(Int(values.unsafe_ptr()))]
    var schema = List[Int64](length=9, fill=Int64(0))
    schema[0] = Int64(Int(format.unsafe_ptr()))
    schema[7] = 1  # a release word (never called here)
    var array = List[Int64](length=10, fill=Int64(0))
    array[0] = 3
    array[3] = 2
    array[5] = Int64(Int(buffers.unsafe_ptr()))
    array[8] = 1
    var table = List[Int64]()
    var pieces = List[Int64]()
    var t = _arrow_table(table, pieces, Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()), 3, 1)
    var held = List[UInt64]()
    var got = table_numeric_array("y", t, ADMIT_ACCEPT_CORE_REALS, held)
    require(got.borrowed and got.address == Int(values.unsafe_ptr()) and got.dtype == MEMBER_F64,
            "one clean float64 chunk: the buffer itself")
    # with a null (a bitmap and a null count): written, the null NaN
    var validity: List[UInt8] = [5]  # rows 0 and 2 valid
    buffers[0] = Int64(Int(validity.unsafe_ptr()))
    array[1] = 1
    var held2 = List[UInt64]()
    var written = table_numeric_array("y", t, ADMIT_ACCEPT_CORE_REALS, held2)
    var p = _F64P(unsafe_from_address=written.address)
    require(not written.borrowed and p[0] == 1.0 and isnan(p[1]) and p[2] == 4.0, "with a null: written, NaN")
    _ = len(values)
    _ = len(format)
    _ = len(buffers)
    _ = len(schema)
    _ = len(array)
    _ = len(table)
    _ = len(pieces)
    _ = len(validity)
    _ = len(held)
    _ = len(held2)


def _integer_x_word(letter: UInt8, raw: UInt64) raises -> UInt32:
    """The float32 word the table X admission writes for ONE 8-byte integer Arrow column of `letter` ("l" int64, "L"
    uint64) holding `raw` (and a second row 3)."""
    var values: List[UInt64] = [raw, 3]
    var format: List[UInt8] = [letter, 0]
    var buffers: List[Int64] = [0, Int64(Int(values.unsafe_ptr()))]
    var schema = List[Int64](length=9, fill=Int64(0))
    schema[0] = Int64(Int(format.unsafe_ptr()))
    schema[7] = 1
    var array = List[Int64](length=10, fill=Int64(0))
    array[0] = 2
    array[3] = 2
    array[5] = Int64(Int(buffers.unsafe_ptr()))
    array[8] = 1
    var table = List[Int64]()
    var pieces = List[Int64]()
    var t = _arrow_table(table, pieces, Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()), 2, 1)
    var held = List[UInt64]()
    var x = table_admit("X", t, held)
    var word = _U32P(unsafe_from_address=x.dense)[]
    _ = len(values)
    _ = len(format)
    _ = len(buffers)
    _ = len(schema)
    _ = len(array)
    _ = len(table)
    _ = len(pieces)
    _ = len(held)
    return word


def test_arrow_integer_x_rounds_as_the_strided_x_of_its_dtype() raises:
    # audit interchange (one rule per input dtype, whatever the container): 2^53 + 2^29 + 1 rounds to 2^53 through
    # float64 (two ties to even) and to 2^53 + 2^30 in one rounding. A SIGNED column is cast as a strided int64 X is (the
    # member's classical float32 words, through float64); a uint64 column as a strided uint64 X is (`cast_f32_bits`,
    # once: the strided admission converts it)
    var v = UInt64(9007199791611905)
    var signed = _integer_x_word(108, v)  # "l": int64
    require(signed == classical_f32_bits(v, CAST_KIND_SIGNED, 8) and signed == UInt32(0x5A000000),
            "an int64 Arrow X column: the strided int64 X's word (through float64)")
    var unsigned = _integer_x_word(76, v)  # "L": uint64
    require(unsigned == cast_f32_bits(v, CAST_KIND_UNSIGNED, 8) and unsigned == UInt32(0x5A000001),
            "a uint64 Arrow X column: the strided uint64 X's word (one rounding)")


def test_a_fixed_size_list_is_the_strided_matrix() raises:
    var values: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var child_format: List[UInt8] = [102, 0]  # "f"
    var list_format: List[UInt8] = [43, 119, 58, 51, 0]  # "+w:3"
    var child_buffers: List[Int64] = [0, Int64(Int(values.unsafe_ptr()))]
    var child_schema = List[Int64](length=9, fill=Int64(0))
    child_schema[0] = Int64(Int(child_format.unsafe_ptr()))
    child_schema[7] = 1
    var child = List[Int64](length=10, fill=Int64(0))
    child[0] = 6
    child[3] = 2
    child[5] = Int64(Int(child_buffers.unsafe_ptr()))
    child[8] = 1
    var schema_children: List[Int64] = [Int64(Int(child_schema.unsafe_ptr()))]
    var array_children: List[Int64] = [Int64(Int(child.unsafe_ptr()))]
    var parent_buffers: List[Int64] = [0]
    var schema = List[Int64](length=9, fill=Int64(0))
    schema[0] = Int64(Int(list_format.unsafe_ptr()))
    schema[4] = 1
    schema[5] = Int64(Int(schema_children.unsafe_ptr()))
    schema[7] = 1
    var array = List[Int64](length=10, fill=Int64(0))
    array[0] = 2
    array[3] = 1
    array[4] = 1
    array[5] = Int64(Int(parent_buffers.unsafe_ptr()))
    array[6] = Int64(Int(array_children.unsafe_ptr()))
    array[8] = 1
    var table = List[Int64]()
    var pieces = List[Int64]()
    var t = _arrow_table(table, pieces, Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()), 2, 3)
    var held = List[UInt64]()
    var got = table_numeric_array("X", t, ADMIT_ACCEPT_CORE_REALS, held)
    require(got.borrowed and got.address == Int(values.unsafe_ptr()) and got.rows == 2 and got.cols == 3
            and got.rank == 2 and got.dtype == MEMBER_F32, "a 2 x 3 float32 matrix read in place")
    _ = len(values)
    _ = len(child_format)
    _ = len(list_format)
    _ = len(child_buffers)
    _ = len(child_schema)
    _ = len(child)
    _ = len(schema_children)
    _ = len(array_children)
    _ = len(parent_buffers)
    _ = len(schema)
    _ = len(array)
    _ = len(table)
    _ = len(pieces)
    _ = len(held)


def _result_of_six() raises -> Int:
    """A RESULT with one float32 2 x 3 field "x" holding 1 .. 6."""
    var bytes = List[UInt8](length=24, fill=UInt8(0))
    var p = _F32P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    for i in range(6):  # small-loop(the field's six values)
        p[i] = Float32(i + 1)
    var fields = List[ResultArray]()
    fields.append(ResultArray(String("x"), MEMBER_F32, 2, 2, 3, bytes^))
    return result_mint(-1, fields^)


def test_a_result_field_out_as_dlpack_without_a_copy() raises:
    var handle = _result_of_six()
    var field_at = Int(result_at(handle)[].arrays[result_field(result_at(handle), "x")].data.unsafe_ptr())
    var managed = result_export_dlpack(handle, "x", OUT_DLPACK_VERSIONED)
    var desc = List[Int64](length=22, fill=Int64(0))
    var info = List[Int64](length=4, fill=Int64(0))
    dlpack_describe(managed, DLPACK_VERSIONED, Int(desc.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(desc[0]) == field_at and Int(desc[1]) == MEMBER_F32 and Int(desc[6]) == 2 and Int(desc[7]) == 3,
            "the tensor is the field's own bytes")
    require(Int(info[1]) == 0, "a result field's versioned export is read-only")
    # the handle first, then the deleter: the bytes stay until the deleter
    result_release(handle)
    require(_F32P(unsafe_from_address=Int(desc[0]))[5] == 6.0, "the export still reads the bytes after the free")
    dlpack_free(managed, DLPACK_VERSIONED)
    # the deleter first, then the handle
    var second = _result_of_six()
    var m2 = result_export_dlpack(second, "x", 0)
    dlpack_free(m2, 0)
    var got = List[Float32](length=6, fill=Float32(0))
    result_copy(result_at(second)[].arrays[0], Int(got.unsafe_ptr()), 24, -1)
    require(got[0] == 1.0 and got[5] == 6.0, "the handle reads the field after the export's deleter")
    result_release(second)
    _ = len(desc)
    _ = len(info)
    _ = len(got)


def _device_result(counter: Int, address: Int) raises -> Int:
    """Lane w683: a RESULT whose one field "output0" is a DEVICE FIELD (core/result_array.mojo `result_device_field`)
    of float32 (2, 5) at the made-up device address `address` (never read: no device here), DLPack device kDLROCM 10 id
    0, its owner word `counter` and the counting free `_count_once`."""
    var free: _Callback = _count_once
    var fields = List[ResultArray]()
    var shape: List[Int] = [2, 5]
    fields.append(result_device_field(String("output0"), MEMBER_F32, shape, address, 10, 0, counter, _word_of(free)))
    return result_mint(-1, fields^)


def test_a_device_field_out_as_dlpack_and_freed_once() raises:
    """Lane w683 (ABI 17; task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1 item 2): a RESULT
    device field goes out as a DLPack tensor over its DEVICE address with its device type and id (kDLROCM 10, 0), its
    shape and its C strides in elements, not READ_ONLY; a host read and an Arrow export of it are refused in words; its
    free callback runs EXACTLY ONCE, when the last of the handle and the export goes, in either order. The words are
    made up and never dereferenced (no device)."""
    var counter = List[Int64](length=1, fill=Int64(0))
    var at = Int(counter.unsafe_ptr())
    var fake = 0x7F0000001000
    var handle = _device_result(at, fake)
    var managed = result_export_dlpack(handle, "output0", OUT_DLPACK_VERSIONED)
    # a DLManagedTensorVersioned: version 8 bytes, manager_ctx, deleter, flags @24, then the DLTensor @32
    require(Int(_U64P(unsafe_from_address=managed + 24)[]) == 0, "a device field's export is writable (not READ_ONLY)")
    var tensor = managed + 32
    require(Int(_I64P(unsafe_from_address=tensor)[]) == fake, "the tensor's data is the device address")
    require(Int(_I32P(unsafe_from_address=tensor + 8)[]) == 10 and Int(_I32P(unsafe_from_address=tensor + 12)[]) == 0,
            "the tensor's device is kDLROCM 0")
    require(Int(_I32P(unsafe_from_address=tensor + 16)[]) == 2 and Int(_U8P(unsafe_from_address=tensor + 20)[]) == 2
            and Int(_U8P(unsafe_from_address=tensor + 21)[]) == 32, "rank 2, float 32 bits")
    var shape_at = Int(_I64P(unsafe_from_address=tensor + 24)[])
    var strides_at = Int(_I64P(unsafe_from_address=tensor + 32)[])
    require(Int(_I64P(unsafe_from_address=shape_at)[0]) == 2 and Int(_I64P(unsafe_from_address=shape_at)[1]) == 5,
            "the shape (2, 5)")
    require(Int(_I64P(unsafe_from_address=strides_at)[0]) == 5 and Int(_I64P(unsafe_from_address=strides_at)[1]) == 1,
            "C strides in elements (5, 1)")
    var got = List[Float32](length=10, fill=Float32(0))
    var refused = False
    try:
        result_copy(result_at(handle)[].arrays[0], Int(got.unsafe_ptr()), 40, -1)
    except error:
        refused = String(error).find("lives on the device") >= 0
    require(refused, "a host read of a device field is refused in words")
    var array = List[Int64](length=10, fill=Int64(0))
    var schema = List[Int64](length=9, fill=Int64(0))
    var arrow_refused = False
    try:
        result_export_arrow(handle, "output0", Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()))
    except error:
        arrow_refused = String(error).find("lives on the device") >= 0
    require(arrow_refused, "an Arrow export of a device field is refused in words")
    # the handle first: the device words stay for the export; its deleter frees them, once
    result_release(handle)
    require(Int(counter[0]) == 0, "the export still holds the device words after the handle's free")
    dlpack_free(managed, DLPACK_VERSIONED)
    require(Int(counter[0]) == 1, "the last holder freed the device words once")
    # the deleter first, then the handle
    var second = _device_result(at, fake)
    var m2 = result_export_dlpack(second, "output0", 0)
    dlpack_free(m2, 0)
    require(Int(counter[0]) == 1, "the handle still holds the device words after the export's deleter")
    result_release(second)
    require(Int(counter[0]) == 2, "the handle's free freed them, once")
    # never exported: the handle's free frees them
    var third = _device_result(at, fake)
    result_release(third)
    result_release(third)  # (a second free of a dead handle is a no-op)
    require(Int(counter[0]) == 3, "a device field never exported is freed once with its handle")
    _ = len(counter)
    _ = len(got)
    _ = len(array)
    _ = len(schema)


def test_a_result_field_out_as_arrow_without_a_copy() raises:
    var handle = _result_of_six()
    var field_at = Int(result_at(handle)[].arrays[0].data.unsafe_ptr())
    var array = List[Int64](length=10, fill=Int64(0))
    var schema = List[Int64](length=9, fill=Int64(0))
    result_export_arrow(handle, "x", Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()))
    var format = _U8P(unsafe_from_address=Int(schema[0]))
    require(Int(format[0]) == 43 and Int(format[1]) == 119 and Int(format[3]) == 51, "a fixed-size list +w:3")
    require(Int(array[0]) == 2 and Int(array[4]) == 1, "2 rows, one child")
    var child = _I64P(unsafe_from_address=Int(_I64P(unsafe_from_address=Int(array[6]))[0]))
    require(Int(child[0]) == 6 and Int(_I64P(unsafe_from_address=Int(child[5]))[1]) == field_at,
            "the child's values are the field's bytes")
    release_arrow_structs(Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()))
    require(Int(array[8]) == 0 and Int(schema[7]) == 0, "both released (release NULL)")
    var got = List[Float32](length=6, fill=Float32(0))
    result_copy(result_at(handle)[].arrays[0], Int(got.unsafe_ptr()), 24, -1)
    require(got[2] == 3.0, "the handle still reads its field")
    result_release(handle)
    _ = len(array)
    _ = len(schema)
    _ = len(got)


def test_a_lend_releases_its_owner_once() raises:
    var values: List[Int32] = [1, 2, 3]
    var desc = List[Int64](length=22, fill=Int64(0))
    desc[0] = Int64(Int(values.unsafe_ptr()))
    desc[1] = 2  # int32
    desc[2] = 1
    desc[6] = 3
    desc[14] = 4
    var counter = List[Int64](length=1, fill=Int64(0))
    var release: _Callback = _count_once
    var managed = lend_dlpack(Int(desc.unsafe_ptr()), 0, _word_of(release), Int(counter.unsafe_ptr()))
    require(Int(counter[0]) == 0, "not released while the tensor lives")
    # lane w701a: a DLPack 0.x lend has no READ_ONLY flag, so the core knows its own read-only export by its deleter: a
    # plain lend may be written, one given OUT_DLPACK_READ_ONLY (a language's value) carries the mark a write refuses
    var view = List[Int64](length=22, fill=Int64(0))
    var info = List[Int64](length=4, fill=Int64(0))
    dlpack_describe(managed, 0, Int(view.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(info[1]) == 1 and Int(view[4]) == 0, "a plain lend may be written in place")
    dlpack_free(managed, 0)
    require(Int(counter[0]) == 1, "the owner's release ran once")
    var fixed = lend_dlpack(Int(desc.unsafe_ptr()), OUT_DLPACK_READ_ONLY, 0, 0)
    dlpack_describe(fixed, 0, Int(view.unsafe_ptr()), Int(info.unsafe_ptr()))
    require(Int(info[1]) == 0 and Int(view[4]) == ADMIT_STRIDED_READ_ONLY, "a read-only 0.x lend carries its mark")
    dlpack_free(fixed, 0)
    _ = len(view)
    _ = len(info)
    _ = len(values)
    _ = len(desc)


def test_a_lent_matrix_is_a_fixed_size_list_arrow_imports() raises:
    # Every word Arrow C++'s ImportArray / ImportType reads for a fixed-size list of int32 (the forms test's
    # pyarrow.array of a 3 x 2 Array; src/capi/tests/stand_in/stand_in.mojo `_raising_mojolearn_arrow_lend` fills the
    # same words): a NULL child name is refused there ("Expected non-null name in imported array child").
    var values: List[Int32] = [0, 1, 2, 3, 4, 5]
    var desc = List[Int64](length=22, fill=Int64(0))
    desc[0] = Int64(Int(values.unsafe_ptr()))
    desc[1] = 2  # int32
    desc[2] = 2
    desc[6] = 3
    desc[7] = 2
    desc[14] = 8
    desc[15] = 4
    var counter = List[Int64](length=1, fill=Int64(0))
    var release: _Callback = _count_once
    var array = List[Int64](length=10, fill=Int64(0))
    var schema = List[Int64](length=9, fill=Int64(0))
    lend_arrow(Int(desc.unsafe_ptr()), _word_of(release), Int(counter.unsafe_ptr()), Int(array.unsafe_ptr()),
               Int(schema.unsafe_ptr()))
    var format = _U8P(unsafe_from_address=Int(schema[0]))
    require(Int(format[0]) == 43 and Int(format[1]) == 119 and Int(format[2]) == 58 and Int(format[3]) == 50
            and Int(format[4]) == 0, "the parent's format is +w:2")
    require(Int(schema[4]) == 1 and Int(schema[5]) != 0 and Int(schema[6]) == 0 and Int(schema[7]) != 0,
            "the parent schema: one child, no dictionary, a release")
    require(Int(array[0]) == 3 and Int(array[1]) == 0 and Int(array[2]) == 0, "the parent: 3 rows, no null, offset 0")
    require(Int(array[3]) == 1 and Int(_I64P(unsafe_from_address=Int(array[5]))[0]) == 0,
            "the parent: one buffer, the absent validity bitmap")
    require(Int(array[4]) == 1 and Int(array[6]) != 0 and Int(array[7]) == 0 and Int(array[8]) != 0,
            "the parent array: one child, no dictionary, a release")
    var cs = _I64P(unsafe_from_address=Int(_I64P(unsafe_from_address=Int(schema[5]))[0]))
    var child_format = _U8P(unsafe_from_address=Int(cs[0]))
    require(Int(child_format[0]) == 105 and Int(child_format[1]) == 0, "the child's format is i (int32)")
    require(Int(cs[1]) != 0, "the child schema has a name (Arrow C++ refuses a NULL one)")
    var name = _U8P(unsafe_from_address=Int(cs[1]))
    require(Int(name[0]) == 105 and Int(name[1]) == 116 and Int(name[2]) == 101 and Int(name[3]) == 109
            and Int(name[4]) == 0, "the child is named item, Arrow's list child")
    require(Int(cs[3]) == 2, "the child is nullable (ARROW_FLAG_NULLABLE), as Arrow's own list child")
    require(Int(cs[4]) == 0 and Int(cs[6]) == 0 and Int(cs[7]) != 0, "the child schema: no children, a release")
    var ca = _I64P(unsafe_from_address=Int(_I64P(unsafe_from_address=Int(array[6]))[0]))
    require(Int(ca[0]) == 6 and Int(ca[1]) == 0 and Int(ca[2]) == 0, "the child: 6 values, no null, offset 0")
    require(Int(ca[3]) == 2 and Int(ca[4]) == 0 and Int(ca[8]) != 0, "the child: two buffers, no children, a release")
    var child_buffers = _I64P(unsafe_from_address=Int(ca[5]))
    require(Int(child_buffers[0]) == 0 and Int(child_buffers[1]) == Int(values.unsafe_ptr()),
            "the child's buffers: no validity, the lent bytes themselves")
    require(Int(counter[0]) == 0, "not released while the structs live")
    release_arrow_structs(Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()))
    require(Int(array[8]) == 0 and Int(schema[7]) == 0, "both released (release NULL)")
    require(Int(counter[0]) == 1, "the owner's release ran once")
    release_arrow_structs(Int(array.unsafe_ptr()), Int(schema.unsafe_ptr()))
    require(Int(counter[0]) == 1, "a second release call does nothing")
    _ = len(values)
    _ = len(desc)
    _ = len(counter)
    _ = len(array)
    _ = len(schema)


# ---- THE TABLE X'S CATEGORY KEYS (old python_capi/tests/test_gbdt_categorical_inputs.py, in git history, its library
# half): `table_admit` keys a value the same whatever piece kind carries it, so every Python form of one column (list
# rows, object / U / S arrays, pandas object / category / string columns, Arrow string / large_string / chunked / sliced
# / dictionary columns) fits and predicts as list rows. Which piece each Python form becomes is the Python forms test's
# (test_stub_forms.py section J); what GradientBoosting fits from the keys is member_cases_old_python.json py_gbdt_table_*

comptime _TABLE_ROWS = 8


def _table_colors() -> List[String]:
    var colors: List[String] = ["red", "green", "blue", "teal", "red", "green", "blue", "teal"]
    return colors^


def _add_piece(mut pieces: List[Int64], kind: Int, feature: Int, rows: Int, flags: Int, data: Int, aux: Int, text: Int,
               offsets: Int, itemsize: Int, stride: Int, count: Int):
    """Appends one mojolearn_column (MOJOLEARN_COLUMN_WORDS words) to `pieces`."""
    pieces.append(Int64(kind))
    pieces.append(Int64(feature))
    pieces.append(Int64(rows))
    pieces.append(Int64(flags))
    pieces.append(Int64(data))
    pieces.append(Int64(aux))
    pieces.append(Int64(text))
    pieces.append(Int64(offsets))
    pieces.append(Int64(itemsize))
    pieces.append(Int64(stride))
    pieces.append(Int64(count))
    pieces.append(Int64(0))


def _table_of(rows: Int, cols: Int, pieces: List[Int64], mut words: List[Int64]) -> Int:
    """The mojolearn_table of `pieces` (MOJOLEARN_TABLE_WORDS words in `words`); its address."""
    words = List[Int64](length=6, fill=Int64(0))
    words[0] = Int64(rows)
    words[1] = Int64(cols)
    words[2] = Int64(len(pieces) // 12)
    words[3] = Int64(Int(pieces.unsafe_ptr()))
    return Int(words.unsafe_ptr())


def _text_cells(values: List[String], missing_tag: Int, mut tags: List[UInt8], mut aux: List[Int64],
                mut text: List[UInt8], mut offsets: List[Int64]):
    """CELLS storage: each value a text cell, an empty value a cell of tag `missing_tag` (MOJOLEARN_CELL_NONE: None;
    MOJOLEARN_CELL_NA: pandas.NA)."""
    tags = List[UInt8](length=len(values), fill=UInt8(TABLE_CELL_TEXT))
    aux = List[Int64](length=len(values), fill=Int64(0))
    text = List[UInt8]()
    offsets = List[Int64](length=1, fill=Int64(0))
    for i in range(len(values)):
        if values[i].byte_length() == 0:
            tags[i] = UInt8(missing_tag)
        var bytes = values[i].as_bytes()
        for k in range(len(bytes)):
            text.append(bytes[k])
        offsets.append(Int64(len(text)))
    text.append(UInt8(0))  # an address even when no cell is text


def _ucs4_cells(values: List[String], chars: Int) -> List[UInt32]:
    """numpy U storage of ASCII `values`: `chars` UCS4 characters a cell, zero-padded."""
    var cells = List[UInt32](length=len(values) * chars, fill=UInt32(0))
    for i in range(len(values)):
        var bytes = values[i].as_bytes()
        for k in range(len(bytes)):
            cells[i * chars + k] = UInt32(bytes[k])
    return cells^


def _byte_cells(values: List[String], chars: Int) -> List[UInt8]:
    """numpy S storage of `values`: `chars` bytes a cell, zero-padded."""
    var cells = List[UInt8](length=len(values) * chars, fill=UInt8(0))
    for i in range(len(values)):
        var bytes = values[i].as_bytes()
        for k in range(len(bytes)):
            cells[i * chars + k] = bytes[k]
    return cells^


struct _Strings(Movable):
    """A one-chunk Arrow string ("u") or large_string ("U") array of `values` (an empty value a null), hand-built
    (the Arrow C data interface words; no library)."""
    var format: List[UInt8]
    var offsets32: List[Int32]
    var offsets64: List[Int64]
    var data: List[UInt8]
    var validity: List[UInt8]
    var buffers: List[Int64]
    var schema: List[Int64]
    var array: List[Int64]

    def __init__(out self, values: List[String], large: Bool):
        var format = List[UInt8](length=2, fill=UInt8(0))
        format[0] = UInt8(85) if large else UInt8(117)
        var offsets32 = List[Int32](length=1, fill=Int32(0))
        var offsets64 = List[Int64](length=1, fill=Int64(0))
        var data = List[UInt8]()
        var validity = List[UInt8](length=len(values) // 8 + 1, fill=UInt8(0))
        var nulls = 0
        for i in range(len(values)):
            var bytes = values[i].as_bytes()
            for k in range(len(bytes)):
                data.append(bytes[k])
            if values[i].byte_length() > 0:
                validity[i // 8] = validity[i // 8] | (UInt8(1) << UInt8(i % 8))
            else:
                nulls += 1
            offsets32.append(Int32(len(data)))
            offsets64.append(Int64(len(data)))
        data.append(UInt8(0))  # an address even when every value is empty
        var buffers = List[Int64](length=3, fill=Int64(0))
        if nulls > 0:
            buffers[0] = Int64(Int(validity.unsafe_ptr()))
        buffers[1] = Int64(Int(offsets64.unsafe_ptr())) if large else Int64(Int(offsets32.unsafe_ptr()))
        buffers[2] = Int64(Int(data.unsafe_ptr()))
        var schema = List[Int64](length=9, fill=Int64(0))
        schema[0] = Int64(Int(format.unsafe_ptr()))
        schema[7] = 1  # a release word (never called here)
        var array = List[Int64](length=10, fill=Int64(0))
        array[0] = Int64(len(values))
        array[1] = Int64(nulls)
        array[3] = 3
        array[5] = Int64(Int(buffers.unsafe_ptr()))
        array[8] = 1
        self.format = format^
        self.offsets32 = offsets32^
        self.offsets64 = offsets64^
        self.data = data^
        self.validity = validity^
        self.buffers = buffers^
        self.schema = schema^
        self.array = array^

    def array_at(self) -> Int:
        return Int(self.array.unsafe_ptr())

    def schema_at(self) -> Int:
        return Int(self.schema.unsafe_ptr())


def _column_keys(name: String, table: Int, rows: Int) raises -> List[UInt64]:
    """The keys `table_admit` gives the one keyed column (feature 0) of `table`."""
    var held = List[UInt64]()
    var got = table_admit(name, table, held)
    require(got.keyed >= 1 and got.first_keyed == 0, "column 0 is keyed")
    var kp = _U64P(unsafe_from_address=got.keys)
    var keys = List[UInt64](length=rows, fill=UInt64(0))
    for r in range(rows):
        keys[r] = kp[r]
    _ = len(held)
    return keys^


def _same_keys(a: List[UInt64], b: List[UInt64]) -> Bool:
    if len(a) != len(b):
        return False
    for r in range(len(a)):
        if a[r] != b[r]:
            return False
    return True


def _codes_words(codes: List[Int8], mut desc: List[Int64]) -> Int:
    """The rank-1 strided descriptor of int8 `codes` (a pandas Categorical's codes); its address."""
    desc = List[Int64](length=22, fill=Int64(0))
    desc[0] = Int64(Int(codes.unsafe_ptr()))
    desc[1] = Int64(MEMBER_I8)
    desc[2] = 1
    desc[6] = Int64(len(codes))
    desc[14] = 1  # the byte stride
    return Int(desc.unsafe_ptr())


def test_a_category_is_one_key_whatever_piece_carries_it() raises:
    # (old test_object_array_matches_list_rows, test_unicode_and_bytes_arrays_with_numeric_text,
    # test_pandas_columns_match_list_rows, test_pandas_python_string_column, test_pandas_category_codes_are_not_the_
    # categories, test_arrow_string_column_matches_list_rows, test_arrow_large_string_and_chunked,
    # test_arrow_sliced_chunk_offsets, test_arrow_dictionary_column, test_arrow_categories_of_a_categorical,
    # test_arrow_fit_object_predict_agree: each form predicts as list rows because its keys are list rows' keys)
    var colors = _table_colors()
    var n = _TABLE_ROWS
    # CELLS: list rows, an object array, a pandas object or Python-string column
    var tags = List[UInt8]()
    var aux = List[Int64]()
    var text = List[UInt8]()
    var offsets = List[Int64]()
    _text_cells(colors, TABLE_CELL_NONE, tags, aux, text, offsets)
    var cells = List[Int64]()
    _add_piece(cells, TABLE_COLUMN_CELLS, 0, n, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    var cells_table = List[Int64]()
    var want = _column_keys("X", _table_of(n, 1, cells, cells_table), n)
    require(want[0] == want[4] and want[1] == want[5] and want[0] != want[1] and want[1] != want[2]
            and want[2] != want[3] and want[0] != want[3], "four categories, each value its own key")
    # FIXED_TEXT: numpy U (UCS4, 5 characters a cell) and S (bytes)
    var u = _ucs4_cells(colors, 5)
    var u_pieces = List[Int64]()
    _add_piece(u_pieces, TABLE_COLUMN_FIXED_TEXT, 0, n, TABLE_FIXED_UCS4, Int(u.unsafe_ptr()), 0, 0, 0, 20, 20, 0)
    var u_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, u_pieces, u_table), n), want), "numpy U: list rows' keys")
    var s = _byte_cells(colors, 5)
    var s_pieces = List[Int64]()
    _add_piece(s_pieces, TABLE_COLUMN_FIXED_TEXT, 0, n, 0, Int(s.unsafe_ptr()), 0, 0, 0, 5, 5, 0)
    var s_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, s_pieces, s_table), n), want), "numpy S: list rows' keys")
    # CODES: a pandas Categorical whose categories are in another order (other codes, the same categories), its
    # categories as text cells and as an Arrow string array (pandas 3)
    var reversed_colors: List[String] = ["teal", "blue", "green", "red"]
    var codes: List[Int8] = [3, 2, 1, 0, 3, 2, 1, 0]
    var desc = List[Int64]()
    var codes_at = _codes_words(codes, desc)
    var cat_tags = List[UInt8]()
    var cat_aux = List[Int64]()
    var cat_text = List[UInt8]()
    var cat_offsets = List[Int64]()
    _text_cells(reversed_colors, TABLE_CELL_NONE, cat_tags, cat_aux, cat_text, cat_offsets)
    var categories = List[Int64]()
    _add_piece(categories, TABLE_COLUMN_CELLS, 0, 4, 0, Int(cat_tags.unsafe_ptr()), Int(cat_aux.unsafe_ptr()),
               Int(cat_text.unsafe_ptr()), Int(cat_offsets.unsafe_ptr()), 0, 0, 0)
    var c_pieces = List[Int64]()
    _add_piece(c_pieces, TABLE_COLUMN_CODES, 0, n, 0, codes_at, Int(categories.unsafe_ptr()), 0, 0, 0, 0, 1)
    var c_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, c_pieces, c_table), n), want),
            "a Categorical: its codes mapped to list rows' keys, whatever the categories' order")
    var arrow_categories = _Strings(reversed_colors, False)
    var arrow_cat_piece = List[Int64]()
    _add_piece(arrow_cat_piece, TABLE_COLUMN_ARROW, 0, 4, 0, arrow_categories.array_at(),
               arrow_categories.schema_at(), 0, 0, 0, 0, 0)
    var ca_pieces = List[Int64]()
    _add_piece(ca_pieces, TABLE_COLUMN_CODES, 0, n, 0, codes_at, Int(arrow_cat_piece.unsafe_ptr()), 0, 0, 0, 0, 1)
    var ca_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, ca_pieces, ca_table), n), want),
            "a Categorical of Arrow text categories: list rows' keys")
    # ARROW: string, large_string, two chunks, a slice (offset 7) and a dictionary of int8 indices
    var utf8 = _Strings(colors, False)
    var a_pieces = List[Int64]()
    _add_piece(a_pieces, TABLE_COLUMN_ARROW, 0, n, 0, utf8.array_at(), utf8.schema_at(), 0, 0, 0, 0, 0)
    var a_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, a_pieces, a_table), n), want), "Arrow string: the keys")
    var large = _Strings(colors, True)
    var l_pieces = List[Int64]()
    _add_piece(l_pieces, TABLE_COLUMN_ARROW, 0, n, 0, large.array_at(), large.schema_at(), 0, 0, 0, 0, 0)
    var l_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, l_pieces, l_table), n), want), "Arrow large_string")
    var head: List[String] = ["red", "green", "blue"]
    var tail: List[String] = ["teal", "red", "green", "blue", "teal"]
    var first = _Strings(head, False)
    var second = _Strings(tail, True)
    var chunked = List[Int64]()
    _add_piece(chunked, TABLE_COLUMN_ARROW, 0, 3, 0, first.array_at(), first.schema_at(), 0, 0, 0, 0, 0)
    _add_piece(chunked, TABLE_COLUMN_ARROW, 0, 5, 0, second.array_at(), second.schema_at(), 0, 0, 0, 0, 0)
    var k_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, chunked, k_table), n), want), "two chunks, in row order")
    var padded: List[String] = ["pad", "pad", "pad", "pad", "pad", "pad", "pad", "red", "green", "blue", "teal",
                                "red", "green", "blue", "teal", "pad", "pad", "pad"]
    var sliced = _Strings(padded, False)
    sliced.array[0] = Int64(n)  # the slice's length
    sliced.array[2] = 7  # its offset into the larger array
    var sl_pieces = List[Int64]()
    _add_piece(sl_pieces, TABLE_COLUMN_ARROW, 0, n, 0, sliced.array_at(), sliced.schema_at(), 0, 0, 0, 0, 0)
    var sl_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, sl_pieces, sl_table), n), want), "a slice: its offset read")
    var dictionary: List[String] = ["red", "green", "blue", "teal"]
    var values = _Strings(dictionary, False)
    var indices: List[Int8] = [0, 1, 2, 3, 0, 1, 2, 3]
    var index_format: List[UInt8] = [99, 0]  # "c": int8 indices
    var index_buffers: List[Int64] = [0, Int64(Int(indices.unsafe_ptr()))]
    var index_schema = List[Int64](length=9, fill=Int64(0))
    index_schema[0] = Int64(Int(index_format.unsafe_ptr()))
    index_schema[6] = Int64(values.schema_at())
    index_schema[7] = 1
    var index_array = List[Int64](length=10, fill=Int64(0))
    index_array[0] = Int64(n)
    index_array[3] = 2
    index_array[5] = Int64(Int(index_buffers.unsafe_ptr()))
    index_array[7] = Int64(values.array_at())
    index_array[8] = 1
    var d_pieces = List[Int64]()
    _add_piece(d_pieces, TABLE_COLUMN_ARROW, 0, n, 0, Int(index_array.unsafe_ptr()), Int(index_schema.unsafe_ptr()),
               0, 0, 0, 0, 0)
    var d_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, d_pieces, d_table), n), want), "an Arrow dictionary")
    _ = len(tags)
    _ = len(aux)
    _ = len(text)
    _ = len(offsets)
    _ = len(cells)
    _ = len(u)
    _ = len(s)
    _ = len(codes)
    _ = len(desc)
    _ = len(cat_tags)
    _ = len(cat_aux)
    _ = len(cat_text)
    _ = len(cat_offsets)
    _ = len(categories)
    _ = arrow_categories.array_at()
    _ = len(arrow_cat_piece)
    _ = utf8.array_at()
    _ = large.array_at()
    _ = first.array_at()
    _ = second.array_at()
    _ = sliced.array_at()
    _ = values.array_at()
    _ = len(indices)
    _ = len(index_format)
    _ = len(index_buffers)
    _ = len(index_schema)
    _ = len(index_array)
    _ = len(u_pieces)
    _ = len(s_pieces)
    _ = len(c_pieces)
    _ = len(ca_pieces)
    _ = len(a_pieces)
    _ = len(l_pieces)
    _ = len(chunked)
    _ = len(sl_pieces)
    _ = len(d_pieces)
    _ = len(cells_table)
    _ = len(u_table)
    _ = len(s_table)
    _ = len(c_table)
    _ = len(ca_table)
    _ = len(a_table)
    _ = len(l_table)
    _ = len(k_table)
    _ = len(sl_table)
    _ = len(d_table)


def test_a_missing_value_is_the_one_missing_category_in_every_piece() raises:
    # (old test_pandas_missing_is_one_category and test_arrow_missing_is_one_category: None, pandas.NA, a
    # Categorical's code -1 and an Arrow null fit as the same rows with None)
    var colors = _table_colors()
    colors[0] = String("")
    colors[5] = String("")
    var n = _TABLE_ROWS
    var tags = List[UInt8]()
    var aux = List[Int64]()
    var text = List[UInt8]()
    var offsets = List[Int64]()
    _text_cells(colors, TABLE_CELL_NONE, tags, aux, text, offsets)
    var none_pieces = List[Int64]()
    _add_piece(none_pieces, TABLE_COLUMN_CELLS, 0, n, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    var none_table = List[Int64]()
    var want = _column_keys("X", _table_of(n, 1, none_pieces, none_table), n)
    require(want[0] == CATEGORY_KEY_MISSING and want[5] == CATEGORY_KEY_MISSING and want[1] != CATEGORY_KEY_MISSING,
            "None: the missing key")
    var na_tags = List[UInt8]()
    var na_aux = List[Int64]()
    var na_text = List[UInt8]()
    var na_offsets = List[Int64]()
    _text_cells(colors, TABLE_CELL_NA, na_tags, na_aux, na_text, na_offsets)
    var na_pieces = List[Int64]()
    _add_piece(na_pieces, TABLE_COLUMN_CELLS, 0, n, 0, Int(na_tags.unsafe_ptr()), Int(na_aux.unsafe_ptr()),
               Int(na_text.unsafe_ptr()), Int(na_offsets.unsafe_ptr()), 0, 0, 0)
    var na_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, na_pieces, na_table), n), want), "pandas.NA is None's key")
    var present: List[String] = ["red", "green", "blue", "teal"]
    var codes: List[Int8] = [-1, 1, 2, 3, 0, -1, 2, 3]
    var desc = List[Int64]()
    var codes_at = _codes_words(codes, desc)
    var cat_tags = List[UInt8]()
    var cat_aux = List[Int64]()
    var cat_text = List[UInt8]()
    var cat_offsets = List[Int64]()
    _text_cells(present, TABLE_CELL_NONE, cat_tags, cat_aux, cat_text, cat_offsets)
    var categories = List[Int64]()
    _add_piece(categories, TABLE_COLUMN_CELLS, 0, 4, 0, Int(cat_tags.unsafe_ptr()), Int(cat_aux.unsafe_ptr()),
               Int(cat_text.unsafe_ptr()), Int(cat_offsets.unsafe_ptr()), 0, 0, 0)
    var c_pieces = List[Int64]()
    _add_piece(c_pieces, TABLE_COLUMN_CODES, 0, n, 0, codes_at, Int(categories.unsafe_ptr()), 0, 0, 0, 0, 1)
    var c_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, c_pieces, c_table), n), want), "code -1 is None's key")
    var arrow = _Strings(colors, False)  # the empty values are nulls
    var a_pieces = List[Int64]()
    _add_piece(a_pieces, TABLE_COLUMN_ARROW, 0, n, 0, arrow.array_at(), arrow.schema_at(), 0, 0, 0, 0, 0)
    var a_table = List[Int64]()
    require(_same_keys(_column_keys("X", _table_of(n, 1, a_pieces, a_table), n), want), "an Arrow null is None's key")
    _ = len(tags)
    _ = len(aux)
    _ = len(text)
    _ = len(offsets)
    _ = len(na_tags)
    _ = len(na_aux)
    _ = len(na_text)
    _ = len(na_offsets)
    _ = len(codes)
    _ = len(desc)
    _ = len(cat_tags)
    _ = len(cat_aux)
    _ = len(cat_text)
    _ = len(cat_offsets)
    _ = len(categories)
    _ = arrow.array_at()
    _ = len(none_pieces)
    _ = len(na_pieces)
    _ = len(c_pieces)
    _ = len(a_pieces)
    _ = len(none_table)
    _ = len(na_table)
    _ = len(c_table)
    _ = len(a_table)


def test_fixed_width_text_that_spells_numbers_is_read_as_them_and_other_text_refused_by_its_cell() raises:
    # (old test_unicode_and_bytes_arrays_with_numeric_text: a U / S column of numeric text, outside cat_features, is
    # the numbers it spells; test_unicode_array_numeric_column_refused_in_words: an "x" at row 7 of column 1 is
    # refused naming X[7][1]. The keyed column 0 and the numeric column 1 in one table)
    var colors = _table_colors()
    var numbers: List[String] = ["0.5", "-1.25", "2.0", "0.0", "1.5", "-0.5", "3.25", "-2.0"]
    var want: List[Float32] = [0.5, -1.25, 2.0, 0.0, 1.5, -0.5, 3.25, -2.0]
    var n = _TABLE_ROWS
    var color_cells = _ucs4_cells(colors, 5)
    var number_cells = _ucs4_cells(numbers, 5)
    var number_bytes = _byte_cells(numbers, 5)
    var pieces = List[Int64]()
    _add_piece(pieces, TABLE_COLUMN_FIXED_TEXT, 0, n, TABLE_FIXED_UCS4, Int(color_cells.unsafe_ptr()), 0, 0, 0, 20, 20,
               0)
    _add_piece(pieces, TABLE_COLUMN_FIXED_TEXT, 1, n, TABLE_FIXED_UCS4, Int(number_cells.unsafe_ptr()), 0, 0, 0, 20,
               20, 0)
    var table = List[Int64]()
    var held = List[UInt64]()
    var got = table_admit("X", _table_of(n, 2, pieces, table), held)
    var dense = _F32P(unsafe_from_address=got.dense)
    var info = _I64P(unsafe_from_address=got.info)
    for r in range(n):
        require(dense[r * 2 + 1] == want[r], "numpy U numeric text: the number it spells")
    require(got.keyed == 2 and Int(info[TABLE_INFO_WORDS + 1]) == 0, "column 1: every cell a number")
    # (audit w1070a) the column's kind as the table gives it: fixed-width text and cells are no categorical dtype
    require(Int(info[TABLE_INFO_CATEGORICAL]) == 0 and Int(info[TABLE_INFO_WORDS + TABLE_INFO_CATEGORICAL]) == 0,
            "neither column is given as a categorical")
    var byte_pieces = List[Int64]()
    _add_piece(byte_pieces, TABLE_COLUMN_FIXED_TEXT, 0, n, TABLE_FIXED_UCS4, Int(color_cells.unsafe_ptr()), 0, 0, 0,
               20, 20, 0)
    _add_piece(byte_pieces, TABLE_COLUMN_FIXED_TEXT, 1, n, 0, Int(number_bytes.unsafe_ptr()), 0, 0, 0, 5, 5, 0)
    var byte_table = List[Int64]()
    var byte_held = List[UInt64]()
    var as_bytes = table_admit("X", _table_of(n, 2, byte_pieces, byte_table), byte_held)
    var byte_dense = _F32P(unsafe_from_address=as_bytes.dense)
    for r in range(n):
        require(byte_dense[r * 2 + 1] == want[r], "numpy S numeric text: the number it spells")
    var bad: List[String] = ["1.0", "1.0", "1.0", "1.0", "1.0", "1.0", "1.0", "x"]
    var bad_cells = _ucs4_cells(bad, 3)
    var bad_pieces = List[Int64]()
    _add_piece(bad_pieces, TABLE_COLUMN_FIXED_TEXT, 0, n, TABLE_FIXED_UCS4, Int(color_cells.unsafe_ptr()), 0, 0, 0, 20,
               20, 0)
    _add_piece(bad_pieces, TABLE_COLUMN_FIXED_TEXT, 1, n, TABLE_FIXED_UCS4, Int(bad_cells.unsafe_ptr()), 0, 0, 0, 12,
               12, 0)
    var bad_table = List[Int64]()
    var bad_held = List[UInt64]()
    var refused = table_admit("X", _table_of(n, 2, bad_pieces, bad_table), bad_held)
    var bad_info = _I64P(unsafe_from_address=refused.info)
    var why = Int(bad_info[TABLE_INFO_WORDS + 1])
    var row = Int(bad_info[TABLE_INFO_WORDS + 2])
    var place = Int(bad_info[TABLE_INFO_WORDS + 3])
    require(why == TABLE_WHY_TEXT_NOT_NUMBER and row == 7 and place == TABLE_WHERE_CELL, "the first cell, row 7")
    require(table_refusal("X", why, row, place, 1)
            == "ValueError: mojolearn: X[7][1] is not a number; only the cat_features columns may hold text",
            "refused in the old door's words, naming X[7][1]")
    _ = len(colors)
    _ = len(color_cells)
    _ = len(number_cells)
    _ = len(number_bytes)
    _ = len(pieces)
    _ = len(table)
    _ = len(held)
    _ = len(byte_pieces)
    _ = len(byte_table)
    _ = len(byte_held)
    _ = len(bad_cells)
    _ = len(bad_pieces)
    _ = len(bad_table)
    _ = len(bad_held)


def test_an_arrow_text_column_outside_cat_features_and_another_arrow_type_are_refused_by_name() raises:
    # (old test_arrow_column_outside_cat_features_refused: an Arrow text column is keyed with its numbers NaN and the
    # reason "outside cat_features" kept for a feature that is no cat_features column; test_arrow_numeric_type_refused_
    # by_name: an Arrow column that is neither text nor numbers is refused naming its Arrow type. An int64 Arrow column
    # is read as its numbers since the core's audit doors-data K (`_arrow_number_kind`; this file's
    # test_arrow_integer_x_rounds_as_the_strided_x_of_its_dtype), so the old Int64Array refusal is BinaryArray's here)
    var colors = _table_colors()
    var n = _TABLE_ROWS
    var arrow = _Strings(colors, False)
    var pieces = List[Int64]()
    _add_piece(pieces, TABLE_COLUMN_ARROW, 0, n, 0, arrow.array_at(), arrow.schema_at(), 0, 0, 0, 0, 0)
    var table = List[Int64]()
    var held = List[UInt64]()
    var got = table_admit("X", _table_of(n, 1, pieces, table), held)
    var info = _I64P(unsafe_from_address=got.info)
    require(Int(info[1]) == TABLE_WHY_ARROW_OUTSIDE and isnan(_F32P(unsafe_from_address=got.dense)[0]),
            "an Arrow text column: keyed, its numbers NaN, outside cat_features kept as its reason")
    require(table_refusal("X", Int(info[1]), Int(info[2]), Int(info[3]), 0).find("outside cat_features") >= 0,
            "the reason's words name cat_features")
    var binary = _Strings(colors, False)
    binary.format[0] = UInt8(122)  # "z": binary
    var b_pieces = List[Int64]()
    _add_piece(b_pieces, TABLE_COLUMN_ARROW, 0, n, 0, binary.array_at(), binary.schema_at(), 0, 0, 0, 0, 0)
    var b_table = List[Int64]()
    var b_held = List[UInt64]()
    var named = False
    try:
        _ = table_admit("X", _table_of(n, 1, b_pieces, b_table), b_held)
    except e:
        named = String(e).find("BinaryArray") >= 0
    require(named, "an Arrow binary column is refused naming its Arrow type")
    _ = arrow.array_at()
    _ = binary.array_at()
    _ = len(pieces)
    _ = len(table)
    _ = len(held)
    _ = len(b_pieces)
    _ = len(b_table)
    _ = len(b_held)


def test_an_eval_set_table_is_keyed_as_x_and_refused_under_its_own_name() raises:
    # (old test_eval_set_text_forms_agree and test_eval_set_text_outside_cat_features_refused: the held-out X of
    # eval_set goes through the same admission, its keys those of X's form, its refusals naming "eval_set X")
    var colors = _table_colors()
    var n = _TABLE_ROWS
    var tags = List[UInt8]()
    var aux = List[Int64]()
    var text = List[UInt8]()
    var offsets = List[Int64]()
    _text_cells(colors, TABLE_CELL_NONE, tags, aux, text, offsets)
    var pieces = List[Int64]()
    _add_piece(pieces, TABLE_COLUMN_CELLS, 0, n, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    var table = List[Int64]()
    var as_x = _column_keys("X", _table_of(n, 1, pieces, table), n)
    require(_same_keys(_column_keys("eval_set X", _table_of(n, 1, pieces, table), n), as_x),
            "an eval_set table: the keys X's table gets")
    var both = List[Int64]()
    _add_piece(both, TABLE_COLUMN_CELLS, 0, n, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    _add_piece(both, TABLE_COLUMN_CELLS, 1, n, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    var both_table = List[Int64]()
    var held = List[UInt64]()
    var got = table_admit("eval_set X", _table_of(n, 2, both, both_table), held)
    var info = _I64P(unsafe_from_address=got.info)
    var why = Int(info[TABLE_INFO_WORDS + 1])
    require(why == TABLE_WHY_NOT_NUMBER and Int(info[TABLE_INFO_WORDS + 2]) == 0, "column 1's first text cell, row 0")
    require(table_refusal("eval_set X", why, 0, TABLE_WHERE_CELL, 1).find("eval_set X[0][1] is not a number") >= 0,
            "refused naming eval_set X[0][1]")
    _ = len(tags)
    _ = len(aux)
    _ = len(text)
    _ = len(offsets)
    _ = len(pieces)
    _ = len(table)
    _ = len(both)
    _ = len(both_table)
    _ = len(held)


# ---- AN ARROW DICTIONARY OF NUMBERS in a table X (core/admission_table.mojo `_arrow_numbers`): the number column it
# encodes, row r its dictionary value [index r]. Each unit compares it with the plain (decoded) Arrow column, word for
# word; the same fixtures through the other reader are arrow_table_array_check.mojo's.


struct _Numbers(Movable):
    """A one-chunk Arrow primitive array of a one-letter format, hand-built (the Arrow C data interface words; no
    library): `length` elements from element `offset` of `values` (raw words), an optional validity bitmap."""
    var format: List[UInt8]
    var values: List[UInt64]
    var validity: List[UInt8]
    var buffers: List[Int64]
    var schema: List[Int64]
    var array: List[Int64]

    def __init__(out self, letter: Int, length: Int, offset: Int, var values: List[UInt64], var validity: List[UInt8]):
        var format = List[UInt8](length=2, fill=UInt8(0))
        format[0] = UInt8(letter)
        var buffers = List[Int64](length=2, fill=Int64(0))
        if len(validity) > 0:
            buffers[0] = Int64(Int(validity.unsafe_ptr()))
        buffers[1] = Int64(Int(values.unsafe_ptr()))
        var schema = List[Int64](length=9, fill=Int64(0))
        schema[0] = Int64(Int(format.unsafe_ptr()))
        schema[7] = 1  # a release word (never called here)
        var array = List[Int64](length=10, fill=Int64(0))
        array[0] = Int64(length)
        array[1] = Int64(-1) if len(validity) > 0 else Int64(0)  # null_count: not computed with a bitmap
        array[2] = Int64(offset)
        array[3] = 2
        array[5] = Int64(Int(buffers.unsafe_ptr()))
        array[8] = 1
        self.format = format^
        self.values = values^
        self.validity = validity^
        self.buffers = buffers^
        self.schema = schema^
        self.array = array^

    def array_at(self) -> Int:
        return Int(self.array.unsafe_ptr())

    def schema_at(self) -> Int:
        return Int(self.schema.unsafe_ptr())


def _raw(values: List[Int], width: Int) -> List[UInt64]:
    """`values` as `width`-byte native (little-endian) integers, two's complement, in whole words."""
    var words = List[UInt64](length=max((len(values) * width + 7) // 8, 1), fill=UInt64(0))
    var p = _U8P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):
        for b in range(width):
            p[i * width + b] = UInt8((values[i] >> (8 * b)) & 255)
    return words^


def _raw_f64(values: List[Float64]) -> List[UInt64]:
    var words = List[UInt64](length=max(len(values), 1), fill=UInt64(0))
    var p = _F64P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):
        p[i] = values[i]
    return words^


def _encode(mut index: _Numbers, schema: Int, array: Int):
    """Makes `index` (integer indices) the DICTIONARY array of the Arrow array at (`schema`, `array`), which the
    caller keeps alive past every read."""
    index.schema[6] = Int64(schema)
    index.array[7] = Int64(array)


def _x_words(array: Int, schema: Int, rows: Int, mut keyed: Int) raises -> List[UInt32]:
    """The float32 words `table_admit` writes for a table X that is ONE column in ONE Arrow piece, and how many of
    its columns are keyed."""
    var pieces = List[Int64]()
    _add_piece(pieces, TABLE_COLUMN_ARROW, 0, rows, 0, array, schema, 0, 0, 0, 0, 0)
    var table = List[Int64]()
    var held = List[UInt64]()
    var x = table_admit("X", _table_of(rows, 1, pieces, table), held)
    keyed = x.keyed
    var dense = _U32P(unsafe_from_address=x.dense)
    var words = List[UInt32](length=rows, fill=UInt32(0))
    for r in range(rows):
        words[r] = dense[r]
    _ = len(pieces)
    _ = len(table)
    _ = len(held)
    return words^


def _same_words(a: List[UInt32], b: List[UInt32]) -> Bool:
    if len(a) != len(b):
        return False
    for r in range(len(a)):
        if a[r] != b[r]:
            return False
    return True


def _x_refusal(array: Int, schema: Int, rows: Int) raises -> String:
    """The words `table_admit` refuses that one-piece table X with ("" when it is admitted)."""
    var keyed = 0
    var words = String()
    try:
        _ = _x_words(array, schema, rows, keyed)
    except e:
        words = String(e)
    return words^


def test_an_arrow_dictionary_of_numbers_is_the_number_column_it_encodes() raises:
    # int64 values under int8 indices: the plain int64 column's words (2^53 + 2^29 + 1 through float64, the signed
    # rule of test_arrow_integer_x_rounds_as_the_strided_x_of_its_dtype: the dictionary's values take the plain
    # column's one conversion), and never its indices
    var long_values: List[Int] = [10, -20, 9007199791611905]
    var long_index: List[Int] = [2, 0, 1, 2, 0]
    var long_plain: List[Int] = [9007199791611905, 10, -20, 9007199791611905, 10]
    var longs = _Numbers(108, 3, 0, _raw(long_values, 8), List[UInt8]())  # "l": int64
    var long_column = _Numbers(99, 5, 0, _raw(long_index, 1), List[UInt8]())  # "c": int8 indices
    _encode(long_column, longs.schema_at(), longs.array_at())
    var long_decoded = _Numbers(108, 5, 0, _raw(long_plain, 8), List[UInt8]())
    var keyed = -1
    var plain_keyed = -1
    var got = _x_words(long_column.array_at(), long_column.schema_at(), 5, keyed)
    var want = _x_words(long_decoded.array_at(), long_decoded.schema_at(), 5, plain_keyed)
    # (audit w1070a) its feature is keyed since a dictionary column is a categorical as its table states it (the info
    # row's TABLE_INFO_CATEGORICAL, asserted in the two-chunk unit below); the plain column is not
    require(keyed == 1 and plain_keyed == 0, "a dictionary of numbers: its numbers, and a keyed (categorical) column")
    require(got[0] == UInt32(0x5A000000) and got[1] == UInt32(0x41200000), "its values (10.0 is row 1), not indices")
    require(_same_words(got, want), "an int64 dictionary under int8 indices: the plain int64 column's words")
    # float64 values under uint32 indices
    var real_values: List[Float64] = [1.5, 2.5]
    var real_index: List[Int] = [1, 0, 1]
    var real_plain: List[Float64] = [2.5, 1.5, 2.5]
    var reals = _Numbers(103, 2, 0, _raw_f64(real_values), List[UInt8]())  # "g": float64
    var real_column = _Numbers(73, 3, 0, _raw(real_index, 4), List[UInt8]())  # "I": uint32 indices
    _encode(real_column, reals.schema_at(), reals.array_at())
    var real_decoded = _Numbers(103, 3, 0, _raw_f64(real_plain), List[UInt8]())
    require(_same_words(_x_words(real_column.array_at(), real_column.schema_at(), 3, keyed),
                        _x_words(real_decoded.array_at(), real_decoded.schema_at(), 3, plain_keyed)),
            "a float64 dictionary under uint32 indices: the plain float64 column's words")
    # uint8 values
    var byte_values: List[Int] = [7, 255]
    var byte_index: List[Int] = [1, 1, 0]
    var byte_plain: List[Int] = [255, 255, 7]
    var bytes = _Numbers(67, 2, 0, _raw(byte_values, 1), List[UInt8]())  # "C": uint8
    var byte_column = _Numbers(99, 3, 0, _raw(byte_index, 1), List[UInt8]())
    _encode(byte_column, bytes.schema_at(), bytes.array_at())
    var byte_decoded = _Numbers(67, 3, 0, _raw(byte_plain, 1), List[UInt8]())
    require(_same_words(_x_words(byte_column.array_at(), byte_column.schema_at(), 3, keyed),
                        _x_words(byte_decoded.array_at(), byte_decoded.schema_at(), 3, plain_keyed)),
            "a uint8 dictionary: the plain uint8 column's words")
    # boolean values (bits): value 0 true, value 1 false
    var flag_bits: List[Int] = [0b01]
    var flag_index: List[Int] = [0, 1, 1, 0]
    var flag_plain: List[Int] = [0b1001]
    var flags = _Numbers(98, 2, 0, _raw(flag_bits, 1), List[UInt8]())  # "b": boolean
    var flag_column = _Numbers(99, 4, 0, _raw(flag_index, 1), List[UInt8]())
    _encode(flag_column, flags.schema_at(), flags.array_at())
    var flag_decoded = _Numbers(98, 4, 0, _raw(flag_plain, 1), List[UInt8]())
    var flag_got = _x_words(flag_column.array_at(), flag_column.schema_at(), 4, keyed)
    require(flag_got[0] == UInt32(0x3F800000) and flag_got[1] == UInt32(0)
            and _same_words(flag_got, _x_words(flag_decoded.array_at(), flag_decoded.schema_at(), 4, plain_keyed)),
            "a boolean dictionary: the plain boolean column's words")
    _ = longs.array_at()
    _ = long_column.array_at()
    _ = long_decoded.array_at()
    _ = reals.array_at()
    _ = real_column.array_at()
    _ = real_decoded.array_at()
    _ = bytes.array_at()
    _ = byte_column.array_at()
    _ = byte_decoded.array_at()
    _ = flags.array_at()
    _ = flag_column.array_at()
    _ = flag_decoded.array_at()


def test_a_null_index_and_a_null_dictionary_value_of_a_table_x_are_nan() raises:
    # a null index (row 2) and a null dictionary value (value 1, named by row 1) are NaN, the plain column's nulls
    var real_values: List[Float64] = [1.0, 2.0, 3.0]
    var value_validity: List[UInt8] = [UInt8(0b101)]  # value 1 is null
    var reals = _Numbers(103, 3, 0, _raw_f64(real_values), value_validity^)
    var index: List[Int] = [0, 1, 2, 0]
    var index_validity: List[UInt8] = [UInt8(0b1011)]  # row 2 is null
    var column = _Numbers(99, 4, 0, _raw(index, 1), index_validity^)
    _encode(column, reals.schema_at(), reals.array_at())
    var plain: List[Float64] = [1.0, 0.0, 0.0, 1.0]
    var plain_validity: List[UInt8] = [UInt8(0b1001)]  # rows 1 and 2 are null
    var decoded = _Numbers(103, 4, 0, _raw_f64(plain), plain_validity^)
    var keyed = -1
    var plain_keyed = -1
    var got = _x_words(column.array_at(), column.schema_at(), 4, keyed)
    require(got[0] == UInt32(0x3F800000) and got[1] == UInt32(0x7FC00000) and got[2] == UInt32(0x7FC00000)
            and got[3] == UInt32(0x3F800000), "a null value and a null index: NaN")
    require(_same_words(got, _x_words(decoded.array_at(), decoded.schema_at(), 4, plain_keyed)),
            "the plain float64 column with the same nulls")
    # an integer dictionary's null index is NaN too, as a null of a plain integer column of a table X is
    var long_values: List[Int] = [5, 6]
    var longs = _Numbers(108, 2, 0, _raw(long_values, 8), List[UInt8]())
    var long_index: List[Int] = [1, 0]
    var long_index_validity: List[UInt8] = [UInt8(0b01)]  # row 1 is null
    var long_column = _Numbers(99, 2, 0, _raw(long_index, 1), long_index_validity^)
    _encode(long_column, longs.schema_at(), longs.array_at())
    var long_plain: List[Int] = [6, 0]
    var long_plain_validity: List[UInt8] = [UInt8(0b01)]
    var long_decoded = _Numbers(108, 2, 0, _raw(long_plain, 8), long_plain_validity^)
    require(_same_words(_x_words(long_column.array_at(), long_column.schema_at(), 2, keyed),
                        _x_words(long_decoded.array_at(), long_decoded.schema_at(), 2, plain_keyed)),
            "an int64 dictionary with a null index: the plain int64 column with that null")
    _ = reals.array_at()
    _ = column.array_at()
    _ = decoded.array_at()
    _ = longs.array_at()
    _ = long_column.array_at()
    _ = long_decoded.array_at()


def test_a_sliced_dictionary_column_and_two_chunks_with_different_dictionaries() raises:
    # the index array is a slice (offset 2: its first two indices, 7, are outside the dictionary and never read) and
    # the dictionary array has an offset of its own (1: its values are 10, 20, 30)
    var long_values: List[Int] = [99, 10, 20, 30]
    var longs = _Numbers(108, 3, 1, _raw(long_values, 8), List[UInt8]())
    var index: List[Int] = [7, 7, 2, 0, 1]
    var column = _Numbers(99, 3, 2, _raw(index, 1), List[UInt8]())
    _encode(column, longs.schema_at(), longs.array_at())
    var plain: List[Int] = [30, 10, 20]
    var decoded = _Numbers(108, 3, 0, _raw(plain, 8), List[UInt8]())
    var keyed = -1
    var plain_keyed = -1
    require(_same_words(_x_words(column.array_at(), column.schema_at(), 3, keyed),
                        _x_words(decoded.array_at(), decoded.schema_at(), 3, plain_keyed)),
            "both offsets honoured: the plain column of the slice")
    # two chunks of one column, each with its own dictionary (index 0 is 1 in the first and 5 in the second; the
    # second chunk's indices are uint32), against the plain column in one chunk
    var first_values: List[Int] = [1, 2]
    var second_values: List[Int] = [5, 6, 7]
    var first_dictionary = _Numbers(108, 2, 0, _raw(first_values, 8), List[UInt8]())
    var second_dictionary = _Numbers(108, 3, 0, _raw(second_values, 8), List[UInt8]())
    var first_index: List[Int] = [1, 0]
    var second_index: List[Int] = [2, 2, 0]
    var first = _Numbers(99, 2, 0, _raw(first_index, 1), List[UInt8]())
    var second = _Numbers(73, 3, 0, _raw(second_index, 4), List[UInt8]())
    _encode(first, first_dictionary.schema_at(), first_dictionary.array_at())
    _encode(second, second_dictionary.schema_at(), second_dictionary.array_at())
    var pieces = List[Int64]()
    _add_piece(pieces, TABLE_COLUMN_ARROW, 0, 2, 0, first.array_at(), first.schema_at(), 0, 0, 0, 0, 0)
    _add_piece(pieces, TABLE_COLUMN_ARROW, 0, 3, 0, second.array_at(), second.schema_at(), 0, 0, 0, 0, 0)
    var table = List[Int64]()
    var held = List[UInt64]()
    var x = table_admit("X", _table_of(5, 1, pieces, table), held)
    var dense = _F32P(unsafe_from_address=x.dense)
    # (audit w1070a: keyed, and given as a categorical: a dictionary column is one whatever its values are)
    require(x.keyed == 1 and dense[0] == 2.0 and dense[1] == 1.0 and dense[2] == 7.0 and dense[3] == 7.0
            and dense[4] == 5.0, "each chunk read through its own dictionary, in row order")
    require(Int(_I64P(unsafe_from_address=x.info)[1]) == 0
            and Int(_I64P(unsafe_from_address=x.info)[TABLE_INFO_CATEGORICAL]) == 1,
            "a dictionary of numbers: nothing refuses it as numbers, and the table gives it as a categorical")
    _ = longs.array_at()
    _ = column.array_at()
    _ = decoded.array_at()
    _ = first_dictionary.array_at()
    _ = second_dictionary.array_at()
    _ = first.array_at()
    _ = second.array_at()
    _ = len(pieces)
    _ = len(table)
    _ = len(held)


def test_a_dictionary_index_outside_its_dictionary_and_a_temporal_dictionary_are_refused_in_words() raises:
    var long_values: List[Int] = [1, 2]
    var longs = _Numbers(108, 2, 0, _raw(long_values, 8), List[UInt8]())
    var beyond: List[Int] = [0, 2]
    var above = _Numbers(99, 2, 0, _raw(beyond, 1), List[UInt8]())
    _encode(above, longs.schema_at(), longs.array_at())
    require(_x_refusal(above.array_at(), above.schema_at(), 2).find("an index outside its dictionary") >= 0,
            "index 2 of 2 values is refused")
    var negative: List[Int] = [0, -1]
    var below = _Numbers(99, 2, 0, _raw(negative, 1), List[UInt8]())
    _encode(below, longs.schema_at(), longs.array_at())
    require(_x_refusal(below.array_at(), below.schema_at(), 2).find("an index outside its dictionary") >= 0,
            "index -1 is refused")
    # a dictionary of a temporal type ("tdD", date32) is neither text nor numbers: refused naming its values' format
    var days: List[Int] = [0, 1]
    var dates = _Numbers(116, 2, 0, _raw(days, 4), List[UInt8]())
    var date_format: List[UInt8] = [116, 100, 68, 0]  # "tdD"
    dates.format = date_format^
    dates.schema[0] = Int64(Int(dates.format.unsafe_ptr()))
    var date_index: List[Int] = [0, 1]
    var date_column = _Numbers(99, 2, 0, _raw(date_index, 1), List[UInt8]())
    _encode(date_column, dates.schema_at(), dates.array_at())
    var words = _x_refusal(date_column.array_at(), date_column.schema_at(), 2)
    require(words.find("an Arrow dictionary of format 'tdD' values") >= 0 and words.find("or numbers") >= 0,
            "a dictionary of dates is refused in words that name what is admitted")
    _ = longs.array_at()
    _ = above.array_at()
    _ = below.array_at()
    _ = dates.array_at()
    _ = date_column.array_at()


def test_a_dictionary_of_numbers_in_a_keyed_column_is_keyed_as_the_plain_column() raises:
    # a column whose first chunk is text cells is keyed; its second chunk, a dictionary of numbers (a null index
    # among them), gets the keys the plain number chunk gets (each float32 value's key)
    var texts: List[String] = ["a", "b"]
    var tags = List[UInt8]()
    var aux = List[Int64]()
    var text = List[UInt8]()
    var offsets = List[Int64]()
    _text_cells(texts, TABLE_CELL_NONE, tags, aux, text, offsets)
    var real_values: List[Float64] = [1.5, 2.5]
    var reals = _Numbers(103, 2, 0, _raw_f64(real_values), List[UInt8]())
    var index: List[Int] = [1, 0, 0]
    var index_validity: List[UInt8] = [UInt8(0b011)]  # row 2 is null
    var column = _Numbers(99, 3, 0, _raw(index, 1), index_validity^)
    _encode(column, reals.schema_at(), reals.array_at())
    var plain: List[Float64] = [2.5, 1.5, 0.0]
    var plain_validity: List[UInt8] = [UInt8(0b011)]
    var decoded = _Numbers(103, 3, 0, _raw_f64(plain), plain_validity^)
    var encoded_pieces = List[Int64]()
    _add_piece(encoded_pieces, TABLE_COLUMN_CELLS, 0, 2, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    _add_piece(encoded_pieces, TABLE_COLUMN_ARROW, 0, 3, 0, column.array_at(), column.schema_at(), 0, 0, 0, 0, 0)
    var plain_pieces = List[Int64]()
    _add_piece(plain_pieces, TABLE_COLUMN_CELLS, 0, 2, 0, Int(tags.unsafe_ptr()), Int(aux.unsafe_ptr()),
               Int(text.unsafe_ptr()), Int(offsets.unsafe_ptr()), 0, 0, 0)
    _add_piece(plain_pieces, TABLE_COLUMN_ARROW, 0, 3, 0, decoded.array_at(), decoded.schema_at(), 0, 0, 0, 0, 0)
    var encoded_table = List[Int64]()
    var plain_table = List[Int64]()
    var got = _column_keys("X", _table_of(5, 1, encoded_pieces, encoded_table), 5)
    var want = _column_keys("X", _table_of(5, 1, plain_pieces, plain_table), 5)
    require(_same_keys(got, want) and got[2] != got[3] and got[2] != got[0], "the plain number chunk's keys")
    _ = len(tags)
    _ = len(aux)
    _ = len(text)
    _ = len(offsets)
    _ = reals.array_at()
    _ = column.array_at()
    _ = decoded.array_at()
    _ = len(encoded_pieces)
    _ = len(plain_pieces)
    _ = len(encoded_table)
    _ = len(plain_table)


def test_a_categorical_of_arrow_number_categories_is_its_numbers() raises:
    # a Categorical whose categories are an Arrow number array (plain int64, then a dictionary of float64): every
    # row is its category's number and nothing refuses the column as numbers
    var codes: List[Int8] = [1, 0, 1]
    var desc = List[Int64]()
    var codes_at = _codes_words(codes, desc)
    var long_values: List[Int] = [10, 20]
    var longs = _Numbers(108, 2, 0, _raw(long_values, 8), List[UInt8]())
    var categories = List[Int64]()
    _add_piece(categories, TABLE_COLUMN_ARROW, 0, 2, 0, longs.array_at(), longs.schema_at(), 0, 0, 0, 0, 0)
    var pieces = List[Int64]()
    _add_piece(pieces, TABLE_COLUMN_CODES, 0, 3, 0, codes_at, Int(categories.unsafe_ptr()), 0, 0, 0, 0, 1)
    var table = List[Int64]()
    var held = List[UInt64]()
    var x = table_admit("X", _table_of(3, 1, pieces, table), held)
    var dense = _F32P(unsafe_from_address=x.dense)
    require(x.keyed == 1 and Int(_I64P(unsafe_from_address=x.info)[1]) == 0, "nothing refuses it as numbers")
    # (audit w1070a) a Categorical is a categorical column whatever its categories are: the kind word a reader of
    # dtypes takes (scikit-learn's categorical_features='from_dtype', gbdt/gbdt_member.mojo `_sk_dtype_columns`)
    require(Int(_I64P(unsafe_from_address=x.info)[TABLE_INFO_CATEGORICAL]) == 1, "a Categorical is given as one")
    require(dense[0] == 20.0 and dense[1] == 10.0 and dense[2] == 20.0, "each row its category's number")
    var real_values: List[Float64] = [0.5, 1.5]
    var reals = _Numbers(103, 2, 0, _raw_f64(real_values), List[UInt8]())
    var index: List[Int] = [1, 0]
    var encoded = _Numbers(99, 2, 0, _raw(index, 1), List[UInt8]())  # categories 1.5, 0.5
    _encode(encoded, reals.schema_at(), reals.array_at())
    var encoded_categories = List[Int64]()
    _add_piece(encoded_categories, TABLE_COLUMN_ARROW, 0, 2, 0, encoded.array_at(), encoded.schema_at(), 0, 0, 0, 0, 0)
    var encoded_pieces = List[Int64]()
    _add_piece(encoded_pieces, TABLE_COLUMN_CODES, 0, 3, 0, codes_at, Int(encoded_categories.unsafe_ptr()), 0, 0, 0,
               0, 1)
    var encoded_table = List[Int64]()
    var encoded_held = List[UInt64]()
    var y = table_admit("X", _table_of(3, 1, encoded_pieces, encoded_table), encoded_held)
    var encoded_dense = _F32P(unsafe_from_address=y.dense)
    require(encoded_dense[0] == 0.5 and encoded_dense[1] == 1.5 and encoded_dense[2] == 0.5,
            "categories that are a dictionary of numbers: each row its category's number")
    _ = len(codes)
    _ = len(desc)
    _ = longs.array_at()
    _ = len(categories)
    _ = len(pieces)
    _ = len(table)
    _ = len(held)
    _ = reals.array_at()
    _ = encoded.array_at()
    _ = len(encoded_categories)
    _ = len(encoded_pieces)
    _ = len(encoded_table)
    _ = len(encoded_held)


def test_a_categorical_of_arrow_numbers_is_the_categorical_of_those_numbers() raises:
    # one Categorical, its number categories given as a NUMBERS piece (pandas' numeric categories: a strided int64
    # array) and as an Arrow int64 array: the same numbers and the same keys, word for word (code -1 the missing one)
    var codes: List[Int8] = [1, 0, -1, 1]
    var desc = List[Int64]()
    var codes_at = _codes_words(codes, desc)
    var long_values: List[Int] = [10, 20]
    var longs = _Numbers(108, 2, 0, _raw(long_values, 8), List[UInt8]())
    var arrow_categories = List[Int64]()
    _add_piece(arrow_categories, TABLE_COLUMN_ARROW, 0, 2, 0, longs.array_at(), longs.schema_at(), 0, 0, 0, 0, 0)
    var arrow_pieces = List[Int64]()
    _add_piece(arrow_pieces, TABLE_COLUMN_CODES, 0, 4, 0, codes_at, Int(arrow_categories.unsafe_ptr()), 0, 0, 0, 0, 1)
    var strided_values: List[Int64] = [10, 20]
    var strided = List[Int64](length=22, fill=Int64(0))  # a rank-1 mojolearn_strided of two dense int64
    strided[0] = Int64(Int(strided_values.unsafe_ptr()))
    strided[1] = Int64(MEMBER_I64)
    strided[2] = 1
    strided[6] = 2
    strided[14] = 8
    var number_categories = List[Int64]()
    _add_piece(number_categories, TABLE_COLUMN_NUMBERS, 0, 2, 0, Int(strided.unsafe_ptr()), 0, 0, 0, 0, 0, 0)
    var number_pieces = List[Int64]()
    _add_piece(number_pieces, TABLE_COLUMN_CODES, 0, 4, 0, codes_at, Int(number_categories.unsafe_ptr()), 0, 0, 0, 0,
               1)
    var arrow_table = List[Int64]()
    var number_table = List[Int64]()
    var arrow_held = List[UInt64]()
    var number_held = List[UInt64]()
    var a = table_admit("X", _table_of(4, 1, arrow_pieces, arrow_table), arrow_held)
    var b = table_admit("X", _table_of(4, 1, number_pieces, number_table), number_held)
    var a_dense = _U32P(unsafe_from_address=a.dense)
    var b_dense = _U32P(unsafe_from_address=b.dense)
    var a_keys = _U64P(unsafe_from_address=a.keys)
    var b_keys = _U64P(unsafe_from_address=b.keys)
    var same = a.keyed == 1 and b.keyed == 1
    for r in range(4):
        if a_dense[r] != b_dense[r] or a_keys[r] != b_keys[r]:
            same = False
    require(same, "Arrow number categories: the numbers and keys of the same categories given as numbers")
    require(a_dense[0] == UInt32(0x41A00000) and a_keys[2] == CATEGORY_KEY_MISSING and a_keys[0] != a_keys[1],
            "row 0 is 20.0, code -1 the missing category")
    require(Int(_I64P(unsafe_from_address=a.info)[1]) == Int(_I64P(unsafe_from_address=b.info)[1]),
            "the same reason word for its numbers (none)")
    _ = len(codes)
    _ = len(desc)
    _ = longs.array_at()
    _ = len(arrow_categories)
    _ = len(arrow_pieces)
    _ = len(strided_values)
    _ = len(strided)
    _ = len(number_categories)
    _ = len(number_pieces)
    _ = len(arrow_table)
    _ = len(number_table)
    _ = len(arrow_held)
    _ = len(number_held)


def test_every_index_width_and_sign_of_a_table_x_dictionary() raises:
    # the eight index types ("c" "C" "s" "S" "i" "I" "l" "L": int8 .. uint64) name the same values
    var letters: List[Int] = [99, 67, 115, 83, 105, 73, 108, 76]
    var sizes: List[Int] = [1, 1, 2, 2, 4, 4, 8, 8]
    var real_values: List[Float64] = [1.5, 2.5, 3.5]
    var index: List[Int] = [2, 0, 1]
    var plain: List[Float64] = [3.5, 1.5, 2.5]
    var decoded = _Numbers(103, 3, 0, _raw_f64(plain), List[UInt8]())
    var keyed = -1
    var want = _x_words(decoded.array_at(), decoded.schema_at(), 3, keyed)
    for which in range(len(letters)):
        var reals = _Numbers(103, 3, 0, _raw_f64(real_values), List[UInt8]())
        var column = _Numbers(letters[which], 3, 0, _raw(index, sizes[which]), List[UInt8]())
        _encode(column, reals.schema_at(), reals.array_at())
        var got = _x_words(column.array_at(), column.schema_at(), 3, keyed)
        require(keyed == 0 and _same_words(got, want),
                "indices of format " + String(letters[which]) + ": the plain float64 column's words")
        _ = reals.array_at()
        _ = column.array_at()
    # an unsigned index is read unsigned: the byte 128 under uint8 names value 128 of 129; under int8 it is -128,
    # outside every dictionary
    var many = List[Int](length=129, fill=7)
    many[128] = 42
    var wide_dictionary = _Numbers(108, 129, 0, _raw(many, 8), List[UInt8]())
    var high: List[Int] = [128, 0]
    var high_column = _Numbers(67, 2, 0, _raw(high, 1), List[UInt8]())
    _encode(high_column, wide_dictionary.schema_at(), wide_dictionary.array_at())
    var high_got = _x_words(high_column.array_at(), high_column.schema_at(), 2, keyed)
    require(high_got[0] == UInt32(0x42280000) and high_got[1] == UInt32(0x40E00000), "a uint8 index of 128: 42.0")
    var signed_column = _Numbers(99, 2, 0, _raw(high, 1), List[UInt8]())
    _encode(signed_column, wide_dictionary.schema_at(), wide_dictionary.array_at())
    require(_x_refusal(signed_column.array_at(), signed_column.schema_at(), 2).find("an index outside its dictionary")
            >= 0, "the same byte under int8 indices is -128: refused")
    # a uint64 index of 2^63 is outside every dictionary (never a negative number that wraps into it)
    var huge: List[Int] = [0, -9223372036854775807 - 1]
    var huge_column = _Numbers(76, 2, 0, _raw(huge, 8), List[UInt8]())
    _encode(huge_column, wide_dictionary.schema_at(), wide_dictionary.array_at())
    require(_x_refusal(huge_column.array_at(), huge_column.schema_at(), 2).find("an index outside its dictionary")
            >= 0, "a uint64 index of 2^63 is refused")
    _ = decoded.array_at()
    _ = wide_dictionary.array_at()
    _ = high_column.array_at()
    _ = signed_column.array_at()
    _ = huge_column.array_at()


def test_an_empty_dictionary_under_null_indices_of_a_table_x() raises:
    # a dictionary of no values (no values buffer either) whose indices are all null is the plain column of nulls
    # (NaN, floating or integer: a table X's rule); an index that is not null names a value it does not hold
    var index: List[Int] = [0, 0]
    var nothing = List[Float64]()
    var real_nulls: List[UInt8] = [UInt8(0)]  # both rows null
    var no_reals = _Numbers(103, 0, 0, _raw_f64(nothing), List[UInt8]())  # "g": float64, 0 values
    no_reals.buffers[1] = Int64(0)
    var real_column = _Numbers(99, 2, 0, _raw(index, 1), real_nulls^)
    _encode(real_column, no_reals.schema_at(), no_reals.array_at())
    var plain: List[Float64] = [0.0, 0.0]
    var plain_nulls: List[UInt8] = [UInt8(0)]
    var decoded = _Numbers(103, 2, 0, _raw_f64(plain), plain_nulls^)
    var keyed = -1
    var got = _x_words(real_column.array_at(), real_column.schema_at(), 2, keyed)
    require(got[0] == UInt32(0x7FC00000) and got[1] == UInt32(0x7FC00000)
            and _same_words(got, _x_words(decoded.array_at(), decoded.schema_at(), 2, keyed)),
            "an empty floating dictionary under null indices: the plain column of nulls")
    var long_nulls: List[UInt8] = [UInt8(0)]
    var no_longs = _Numbers(108, 0, 0, _raw(index, 8), List[UInt8]())  # "l": int64, 0 values
    no_longs.buffers[1] = Int64(0)
    var long_column = _Numbers(99, 2, 0, _raw(index, 1), long_nulls^)
    _encode(long_column, no_longs.schema_at(), no_longs.array_at())
    require(_same_words(_x_words(long_column.array_at(), long_column.schema_at(), 2, keyed), got),
            "an empty integer dictionary under null indices: NaN, as the nulls of a plain integer column")
    var named = _Numbers(99, 2, 0, _raw(index, 1), List[UInt8]())
    _encode(named, no_reals.schema_at(), no_reals.array_at())
    require(_x_refusal(named.array_at(), named.schema_at(), 2).find("an index outside its dictionary") >= 0,
            "index 0 of an empty dictionary is refused")
    _ = no_reals.array_at()
    _ = real_column.array_at()
    _ = decoded.array_at()
    _ = no_longs.array_at()
    _ = long_column.array_at()
    _ = named.array_at()


def test_a_dictionary_offset_of_a_table_x_moves_its_validity_and_its_bits() raises:
    # the dictionary array's offset counts in its validity bitmap too: values 9, 1, 2 from element 1 (1, 2), the
    # bitmap 0b011 says element 2 (value 1 of the slice) is null. Read without the offset, value 1 would be 2.0
    var real_values: List[Float64] = [9.0, 1.0, 2.0]
    var value_validity: List[UInt8] = [UInt8(0b011)]
    var reals = _Numbers(103, 2, 1, _raw_f64(real_values), value_validity^)
    var index: List[Int] = [0, 1, 0]
    var column = _Numbers(99, 3, 0, _raw(index, 1), List[UInt8]())
    _encode(column, reals.schema_at(), reals.array_at())
    var plain: List[Float64] = [1.0, 0.0, 1.0]
    var plain_validity: List[UInt8] = [UInt8(0b101)]  # row 1 is null
    var decoded = _Numbers(103, 3, 0, _raw_f64(plain), plain_validity^)
    var keyed = -1
    var got = _x_words(column.array_at(), column.schema_at(), 3, keyed)
    require(got[0] == UInt32(0x3F800000) and got[1] == UInt32(0x7FC00000) and got[2] == UInt32(0x3F800000)
            and _same_words(got, _x_words(decoded.array_at(), decoded.schema_at(), 3, keyed)),
            "a dictionary's offset is added in its validity bitmap")
    # a boolean dictionary's values are bits from its offset: bits 0b010 from bit 1 are true, false
    var flag_bits: List[Int] = [0b010]
    var flag_index: List[Int] = [0, 1, 1, 0]
    var flag_plain: List[Int] = [0b1001]
    var flags = _Numbers(98, 2, 1, _raw(flag_bits, 1), List[UInt8]())  # "b": boolean
    var flag_column = _Numbers(99, 4, 0, _raw(flag_index, 1), List[UInt8]())
    _encode(flag_column, flags.schema_at(), flags.array_at())
    var flag_decoded = _Numbers(98, 4, 0, _raw(flag_plain, 1), List[UInt8]())
    var flag_got = _x_words(flag_column.array_at(), flag_column.schema_at(), 4, keyed)
    require(flag_got[0] == UInt32(0x3F800000) and flag_got[1] == UInt32(0)
            and _same_words(flag_got, _x_words(flag_decoded.array_at(), flag_decoded.schema_at(), 4, keyed)),
            "a boolean dictionary with an offset: the plain boolean column's words")
    _ = reals.array_at()
    _ = column.array_at()
    _ = decoded.array_at()
    _ = flags.array_at()
    _ = flag_column.array_at()
    _ = flag_decoded.array_at()


def test_a_dictionary_of_a_dictionary_and_a_released_dictionary_of_a_table_x_are_refused_in_words() raises:
    var long_values: List[Int] = [1, 2]
    var longs = _Numbers(108, 2, 0, _raw(long_values, 8), List[UInt8]())
    var index: List[Int] = [0, 1]
    # a dictionary whose values are a dictionary again: its values' format is the inner dictionary's INDICES', never
    # the column's numbers
    var middle = _Numbers(99, 2, 0, _raw(index, 1), List[UInt8]())
    _encode(middle, longs.schema_at(), longs.array_at())
    var outer = _Numbers(99, 2, 0, _raw(index, 1), List[UInt8]())
    _encode(outer, middle.schema_at(), middle.array_at())
    require(_x_refusal(outer.array_at(), outer.schema_at(), 2).find("whose values are a dictionary again") >= 0,
            "a dictionary of a dictionary is refused in words")
    # the dictionary's own ArrowArray and ArrowSchema are exports: released (release word 0), nothing of them is
    # read, in a dictionary of numbers and in a dictionary of text
    var column = _Numbers(99, 2, 0, _raw(index, 1), List[UInt8]())
    _encode(column, longs.schema_at(), longs.array_at())
    require(_x_refusal(column.array_at(), column.schema_at(), 2).byte_length() == 0,
            "admitted while its dictionary is not released")
    longs.array[8] = 0
    require(_x_refusal(column.array_at(), column.schema_at(), 2).find("Arrow dictionary is already released") >= 0,
            "a released dictionary array of numbers is refused")
    longs.array[8] = 1
    longs.schema[7] = 0
    require(_x_refusal(column.array_at(), column.schema_at(), 2).find("Arrow dictionary is already released") >= 0,
            "a released dictionary schema of numbers is refused")
    var names: List[String] = ["a", "b"]
    var strings = _Strings(names, False)
    var text_column = _Numbers(99, 2, 0, _raw(index, 1), List[UInt8]())
    _encode(text_column, strings.schema_at(), strings.array_at())
    require(_x_refusal(text_column.array_at(), text_column.schema_at(), 2).byte_length() == 0,
            "a dictionary of text is admitted while its dictionary is not released")
    strings.array[8] = 0
    require(_x_refusal(text_column.array_at(), text_column.schema_at(), 2).find("Arrow dictionary is already released")
            >= 0, "a released dictionary array of text is refused")
    strings.array[8] = 1
    strings.schema[7] = 0
    require(_x_refusal(text_column.array_at(), text_column.schema_at(), 2).find("Arrow dictionary is already released")
            >= 0, "a released dictionary schema of text is refused")
    _ = longs.array_at()
    _ = middle.array_at()
    _ = outer.array_at()
    _ = column.array_at()
    _ = strings.array_at()
    _ = text_column.array_at()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
