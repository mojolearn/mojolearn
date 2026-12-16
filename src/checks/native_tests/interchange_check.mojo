# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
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
  out, lend         a lent array's release callback is called exactly once, after the last export goes; a lent
                    3 x 2 int32 matrix as Arrow is the fixed-size list Arrow C++'s import takes (parent "+w:2", one
                    validity buffer, one child; the child "i" named "item", nullable, two buffers over the lent
                    bytes, length 6), released once (the forms test's stand-in fills the same words)

Expected values from the definitions; hand-built words (no library, no framework), no fit, no device. Independent
units, run by TestSuite.
"""
from std.testing import TestSuite
from std.math import isnan
from checks.native_tests.testsuite_cases import require
from core.dlpack_in import dlpack_describe, dlpack_free, DLPACK_VERSIONED, DLPACK_LAYOUT_DEVICE
from core.interchange_out import (
    result_export_dlpack, result_export_arrow, lend_dlpack, lend_arrow, release_arrow_structs, OUT_DLPACK_VERSIONED,
)
from core.admission_array import admission_array, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, ADMIT_LAYOUT_STRIDED
from core.arrow_table_plan import table_numeric_array, ARROW_TABLE_COLUMN_ARROW
from core.result_store import ResultArray, result_mint, result_at, result_field, result_release, result_copy
from core.member_abi import MEMBER_F32, MEMBER_F64
# audit interchange: the integer table X words against each strided dtype's cast
from core.admission_table import table_admit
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
    var code = UnsafePointer(to=held).bitcast[Int]()[]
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
    require(Int(desc[3]) == 2 and Int(desc[4]) == 1 and Int(desc[5]) == 0, "CUDA, ordinal 1, stream 0")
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
    dlpack_free(managed, 0)
    require(Int(counter[0]) == 1, "the owner's release ran once")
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
