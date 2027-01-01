# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARROW ARRAY NATIVE CHECK (lane caps-behind-c, 2026-12-10): core/arrow_table_plan.mojo `table_numeric_array`,
a y, a function's array or a method's declared array given as a `mojolearn_table` of Arrow number columns
(MOJOLEARN_X_TABLE in its dtype word): the old door's pyarrow / Polars array read, behind the C interface.

  one column     an int32 column is a vector, written int64 (source int32, the label dtype a classifier keeps)
  two columns    float32 and int64 promote to float64 (`sequence_promote`), row-major rows x cols
  chunks         two pieces of one column fill its rows in order; an Arrow offset is honoured
  nulls          a null of a floating column is NaN; a null of an integer column is refused (pandas' nullable rule)
  dictionary     a dictionary of numbers (int64, float64, uint8, boolean values; int8 and uint32 indices) is the plain
                 column it encodes: the same array, written dtype and label dtype; a null index and a null dictionary
                 value are the column's nulls (NaN in a floating one, refused in an integer one); a sliced index array
                 and a dictionary with an offset; two chunks with different dictionaries; an index outside its
                 dictionary is refused; a dictionary of text or of a temporal type is refused by its values' format;
                 every index width and sign (int8 .. uint64; uint8 128 is value 128, a uint64 of 2^63 is outside); an
                 empty dictionary under null indices; the dictionary's offset in its validity bitmap and in a boolean
                 dictionary's bits; a dictionary of a dictionary and a released dictionary are refused in words
  accept         a reader that takes float32 only gets float32 (no second cast)
  y / weights    (lane caps2-core) the C boundary's y and sample_weight readers: uint8 and boolean labels written
                 int64 with their own label dtype kept, int32 weights written float64, an empty table keeps an address

Expected values from the definitions. Hand-built Arrow C data interface words (no library), no fit, no device: a few
words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from std.math import isnan
from checks.native_tests.testsuite_cases import require
from core.arrow_table_plan import table_numeric_array, TableArray, ARROW_TABLE_COLUMN_ARROW, table_label_word
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BOOL
from core.admission_array import ADMIT_ACCEPT_CORE_REALS, ADMIT_ACCEPT_FLOATS

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I8P = MutPointer[Int8, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]


struct _Column(Movable):
    """One hand-built Arrow column: its format bytes, ArrowSchema words (9), ArrowArray words (10), its two buffer
    pointers and their storage (validity bitmap, values)."""
    var format: List[UInt8]
    var schema: List[Int64]
    var array: List[Int64]
    var buffers: List[Int64]
    var values: List[UInt64]
    var validity: List[UInt8]

    def __init__(out self, letter: Int, length: Int, offset: Int, var values: List[UInt64], var validity: List[UInt8]):
        self.format = List[UInt8](length=2, fill=UInt8(0))
        self.format[0] = UInt8(letter)
        self.values = values^
        self.validity = validity^
        self.buffers = List[Int64](length=2, fill=Int64(0))
        if len(self.validity) > 0:
            self.buffers[0] = Int64(Int(self.validity.unsafe_ptr()))
        self.buffers[1] = Int64(Int(self.values.unsafe_ptr()))
        self.schema = List[Int64](length=9, fill=Int64(0))
        self.schema[0] = Int64(Int(self.format.unsafe_ptr()))
        self.schema[7] = Int64(1)  # a release callback's address (the core never calls it)
        self.array = List[Int64](length=10, fill=Int64(0))
        self.array[0] = Int64(length)
        # null_count (lane interchange: read by the zero-copy rule): -1, "not computed", when a bitmap is given (the
        # fixtures' bitmaps hold nulls), 0 without one, as a producer states it
        self.array[1] = Int64(-1) if len(self.validity) > 0 else Int64(0)
        self.array[2] = Int64(offset)
        self.array[3] = Int64(2)
        self.array[5] = Int64(Int(self.buffers.unsafe_ptr()))
        self.array[8] = Int64(1)

    def schema_at(self) -> Int:
        return Int(self.schema.unsafe_ptr())

    def array_at(self) -> Int:
        return Int(self.array.unsafe_ptr())


def _words(count: Int, width: Int) -> List[UInt64]:
    return List[UInt64](length=max((count * width + 7) // 8, 1), fill=UInt64(0))


def _i32(values: List[Int]) -> List[UInt64]:
    var words = _words(len(values), 4)
    var p = _I32P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = Int32(values[i])
    return words^


def _i64(values: List[Int]) -> List[UInt64]:
    var words = _words(len(values), 8)
    var p = _I64P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = Int64(values[i])
    return words^


def _f32(values: List[Float64]) -> List[UInt64]:
    var words = _words(len(values), 4)
    var p = _F32P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = Float32(values[i])
    return words^


def _admit(rows: Int, cols: Int, columns: List[Int], schemas: List[Int], arrays: List[Int], piece_rows: List[Int],
           accept: Int, mut held: List[UInt64]) raises -> TableArray:
    """A mojolearn_table of ARROW pieces (piece p fills column `columns[p]` with `piece_rows[p]` rows) admitted."""
    var n = len(columns)
    var pieces = List[Int64](length=max(n * 12, 1), fill=Int64(0))
    for p in range(n):  # small-loop(a fixture's pieces)
        pieces[p * 12 + 0] = Int64(ARROW_TABLE_COLUMN_ARROW)
        pieces[p * 12 + 1] = Int64(columns[p])
        pieces[p * 12 + 2] = Int64(piece_rows[p])
        pieces[p * 12 + 4] = Int64(arrays[p])
        pieces[p * 12 + 5] = Int64(schemas[p])
    var table = List[Int64](length=6, fill=Int64(0))
    table[0] = Int64(rows)
    table[1] = Int64(cols)
    table[2] = Int64(n)
    table[3] = Int64(Int(pieces.unsafe_ptr()))
    var t = table_numeric_array("y", Int(table.unsafe_ptr()), accept, held)
    _ = len(pieces)  # read through the table's words up to here
    _ = len(table)
    return t^


def _one(column: _Column, rows: Int, accept: Int, mut held: List[UInt64]) raises -> TableArray:
    var columns: List[Int] = [0]
    var schemas: List[Int] = [column.schema_at()]
    var arrays: List[Int] = [column.array_at()]
    var piece_rows: List[Int] = [rows]
    return _admit(rows, 1, columns, schemas, arrays, piece_rows, accept, held)


def test_one_int32_column_is_an_int64_vector() raises:
    var values: List[Int] = [5, -2, 7]
    var column = _Column(105, 3, 0, _i32(values), List[UInt8]())  # 'i': int32
    var held = List[UInt64]()
    var t = _one(column, 3, 0, held)
    require(t.rank == 1 and t.rows == 3 and t.cols == 1, "one column is a vector of 3")
    require(t.dtype == MEMBER_I64 and t.source == MEMBER_I32, "int32 is written int64, its source int32")
    var p = _I64P(unsafe_from_address=t.address)
    require(p[0] == 5 and p[1] == -2 and p[2] == 7, "the int32 values")
    _ = len(held)
    _ = column.array_at()


def test_float32_and_int64_columns_promote_to_float64() raises:
    var a_values: List[Float64] = [1.5, 2.5]
    var b_values: List[Int] = [3, 4]
    var a = _Column(102, 2, 0, _f32(a_values), List[UInt8]())  # 'f': float32
    var b = _Column(108, 2, 0, _i64(b_values), List[UInt8]())  # 'l': int64
    var columns: List[Int] = [0, 1]
    var schemas: List[Int] = [a.schema_at(), b.schema_at()]
    var arrays: List[Int] = [a.array_at(), b.array_at()]
    var piece_rows: List[Int] = [2, 2]
    var held = List[UInt64]()
    var t = _admit(2, 2, columns, schemas, arrays, piece_rows, 0, held)
    require(t.rank == 2 and t.rows == 2 and t.cols == 2 and t.dtype == MEMBER_F64, "a 2 x 2 float64 matrix")
    var p = _F64P(unsafe_from_address=t.address)
    require(p[0] == 1.5 and p[1] == 3.0 and p[2] == 2.5 and p[3] == 4.0, "row-major rows of the two columns")
    _ = len(held)
    _ = a.array_at()
    _ = b.array_at()


def test_two_chunks_fill_one_column_in_order_with_an_offset() raises:
    var first: List[Int] = [9, 1, 2]
    var second: List[Int] = [3]
    var a = _Column(108, 2, 1, _i64(first), List[UInt8]())  # rows 1 .. 2 of its buffer (offset 1)
    var b = _Column(108, 1, 0, _i64(second), List[UInt8]())
    var columns: List[Int] = [0, 0]
    var schemas: List[Int] = [a.schema_at(), b.schema_at()]
    var arrays: List[Int] = [a.array_at(), b.array_at()]
    var piece_rows: List[Int] = [2, 1]
    var held = List[UInt64]()
    var t = _admit(3, 1, columns, schemas, arrays, piece_rows, 0, held)
    var p = _I64P(unsafe_from_address=t.address)
    require(t.rows == 3 and p[0] == 1 and p[1] == 2 and p[2] == 3, "the chunks in row order, the offset honoured")
    _ = len(held)
    _ = a.array_at()
    _ = b.array_at()


def test_a_null_of_a_floating_column_is_nan() raises:
    var values: List[Float64] = [1.0, 2.0, 3.0]
    var validity: List[UInt8] = [UInt8(0b101)]  # row 1 is null
    var column = _Column(102, 3, 0, _f32(values), validity^)
    var held = List[UInt64]()
    var t = _one(column, 3, 0, held)
    var p = _F32P(unsafe_from_address=t.address)
    require(t.dtype == MEMBER_F32 and p[0] == 1.0 and isnan(p[1]) and p[2] == 3.0, "the null is NaN, float32 kept")
    _ = len(held)
    _ = column.array_at()


def test_a_null_of_an_integer_column_is_refused() raises:
    var values: List[Int] = [1, 2]
    var validity: List[UInt8] = [UInt8(0b01)]  # row 1 is null
    var column = _Column(108, 2, 0, _i64(values), validity^)
    var held = List[UInt64]()
    var refused = False
    try:
        _ = _one(column, 2, 0, held)
    except e:
        refused = String(e).find("missing value in Arrow integer or boolean storage") >= 0
    require(refused, "a null in an integer column is refused in words")
    _ = column.array_at()


def _i8(values: List[Int]) -> List[UInt64]:
    var words = _words(len(values), 1)
    var p = _I8P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = Int8(values[i])
    return words^


def _u8(values: List[Int]) -> List[UInt64]:
    var words = _words(len(values), 1)
    var p = _U8P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = UInt8(values[i])
    return words^


def _u32(values: List[Int]) -> List[UInt64]:
    var words = _words(len(values), 4)
    var p = _U32P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = UInt32(values[i])
    return words^


def _f64(values: List[Float64]) -> List[UInt64]:
    var words = _words(len(values), 8)
    var p = _F64P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        p[i] = values[i]
    return words^


def _encode(mut index: _Column, values: _Column):
    """Makes `index` (a column of integer indices) the DICTIONARY array of `values`: the schema's and the array's
    dictionary words (the Arrow C data interface). The caller keeps `values` alive past every read."""
    index.schema[6] = Int64(values.schema_at())
    index.array[7] = Int64(values.array_at())


def _same_array(a: TableArray, b: TableArray) -> Bool:
    """The same shape, written dtype, source dtype and bytes (a NaN included: every null is the one NaN word)."""
    if a.rows != b.rows or a.cols != b.cols or a.rank != b.rank or a.dtype != b.dtype or a.source != b.source:
        return False
    var width = 4 if a.dtype == MEMBER_F32 else 8
    var pa = _U8P(unsafe_from_address=a.address)
    var pb = _U8P(unsafe_from_address=b.address)
    for i in range(a.rows * a.cols * width):  # small-loop(a fixture's bytes)
        if pa[i] != pb[i]:
            return False
    return True


def _refusal_of(column: _Column, rows: Int) raises -> String:
    """The words `table_numeric_array` refuses the one-column table of `column` with ("" when it is admitted)."""
    var held = List[UInt64]()
    var words = String()
    try:
        _ = _one(column, rows, 0, held)
    except e:
        words = String(e)
    return words^


def test_a_dictionary_of_numbers_is_the_plain_column_it_encodes() raises:
    # row r of a dictionary column is dictionary value [index r]: the array, its written dtype and its source dtype
    # are those of the plain (decoded) column, never the indices'. int64 values under int8 indices:
    var long_values: List[Int] = [10, -20, 30]
    var long_index: List[Int] = [2, 0, 1, 2, 0]
    var long_plain: List[Int] = [30, 10, -20, 30, 10]
    var longs = _Column(108, 3, 0, _i64(long_values), List[UInt8]())  # 'l': int64
    var long_column = _Column(99, 5, 0, _i8(long_index), List[UInt8]())  # 'c': int8 indices
    _encode(long_column, longs)
    var long_decoded = _Column(108, 5, 0, _i64(long_plain), List[UInt8]())
    var held_a = List[UInt64]()
    var held_b = List[UInt64]()
    var got = _one(long_column, 5, 0, held_a)
    var want = _one(long_decoded, 5, 0, held_b)
    require(got.dtype == MEMBER_I64 and got.source == MEMBER_I64 and not got.borrowed,
            "an int64 dictionary: int64, written (its buffer holds indices)")
    require(_same_array(got, want), "an int64 dictionary under int8 indices: the plain int64 column")
    # float64 values under uint32 indices
    var real_values: List[Float64] = [1.5, 2.5]
    var real_index: List[Int] = [1, 0, 1]
    var real_plain: List[Float64] = [2.5, 1.5, 2.5]
    var reals = _Column(103, 2, 0, _f64(real_values), List[UInt8]())  # 'g': float64
    var real_column = _Column(73, 3, 0, _u32(real_index), List[UInt8]())  # 'I': uint32 indices
    _encode(real_column, reals)
    var real_decoded = _Column(103, 3, 0, _f64(real_plain), List[UInt8]())
    var held_c = List[UInt64]()
    var held_d = List[UInt64]()
    require(_same_array(_one(real_column, 3, 0, held_c), _one(real_decoded, 3, 0, held_d)),
            "a float64 dictionary under uint32 indices: the plain float64 column")
    # uint8 values (a label column: its source dtype stays uint8, as the plain column's)
    var byte_values: List[Int] = [7, 255]
    var byte_index: List[Int] = [1, 1, 0]
    var byte_plain: List[Int] = [255, 255, 7]
    var bytes = _Column(67, 2, 0, _u8(byte_values), List[UInt8]())  # 'C': uint8
    var byte_column = _Column(99, 3, 0, _i8(byte_index), List[UInt8]())
    _encode(byte_column, bytes)
    var byte_decoded = _Column(67, 3, 0, _u8(byte_plain), List[UInt8]())
    var held_e = List[UInt64]()
    var held_f = List[UInt64]()
    var byte_got = _one(byte_column, 3, ADMIT_ACCEPT_CORE_REALS, held_e)
    require(byte_got.source == MEMBER_U8
            and _same_array(byte_got, _one(byte_decoded, 3, ADMIT_ACCEPT_CORE_REALS, held_f)),
            "a uint8 dictionary: the plain uint8 column, its label dtype uint8")
    var pieces = List[Int64]()
    var table = List[Int64]()
    var encoded_word = table_label_word(_table_of(byte_column, 3, pieces, table), ADMIT_ACCEPT_CORE_REALS)
    require(encoded_word == table_label_word(_table_of(byte_decoded, 3, pieces, table), ADMIT_ACCEPT_CORE_REALS)
            and encoded_word == MEMBER_U8, "the sizing word of a uint8 dictionary y: uint8, the plain column's")
    # boolean values (bits): value 0 true, value 1 false
    var flag_words = _words(1, 1)
    flag_words[0] = UInt64(0b01)
    var flags = _Column(98, 2, 0, flag_words^, List[UInt8]())  # 'b': boolean
    var flag_index: List[Int] = [0, 1, 1, 0]
    var flag_column = _Column(99, 4, 0, _i8(flag_index), List[UInt8]())
    _encode(flag_column, flags)
    var plain_words = _words(1, 1)
    plain_words[0] = UInt64(0b1001)
    var flag_decoded = _Column(98, 4, 0, plain_words^, List[UInt8]())
    var held_g = List[UInt64]()
    var held_h = List[UInt64]()
    var flag_got = _one(flag_column, 4, ADMIT_ACCEPT_CORE_REALS, held_g)
    require(flag_got.source == MEMBER_BOOL
            and _same_array(flag_got, _one(flag_decoded, 4, ADMIT_ACCEPT_CORE_REALS, held_h)),
            "a boolean dictionary: the plain boolean column")
    _ = len(held_a)
    _ = len(held_b)
    _ = len(held_c)
    _ = len(held_d)
    _ = len(held_e)
    _ = len(held_f)
    _ = len(held_g)
    _ = len(held_h)
    _ = len(pieces)
    _ = len(table)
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


def test_a_null_index_and_a_null_dictionary_value_are_nulls_of_the_column() raises:
    # a floating dictionary: a null index (row 2) and a null dictionary value (value 1, row 1) are NaN, as the plain
    # column's nulls are
    var real_values: List[Float64] = [1.0, 2.0, 3.0]
    var value_validity: List[UInt8] = [UInt8(0b101)]  # value 1 is null
    var reals = _Column(103, 3, 0, _f64(real_values), value_validity^)
    var index: List[Int] = [0, 1, 2, 0]
    var index_validity: List[UInt8] = [UInt8(0b1011)]  # row 2 is null
    var column = _Column(99, 4, 0, _i8(index), index_validity^)
    _encode(column, reals)
    var plain: List[Float64] = [1.0, 0.0, 0.0, 1.0]
    var plain_validity: List[UInt8] = [UInt8(0b1001)]  # rows 1 and 2 are null
    var decoded = _Column(103, 4, 0, _f64(plain), plain_validity^)
    var held_a = List[UInt64]()
    var held_b = List[UInt64]()
    var got = _one(column, 4, 0, held_a)
    var p = _F64P(unsafe_from_address=got.address)
    require(p[0] == 1.0 and isnan(p[1]) and isnan(p[2]) and p[3] == 1.0, "a null value and a null index: NaN")
    require(_same_array(got, _one(decoded, 4, 0, held_b)), "the plain float64 column with the same nulls")
    # an integer dictionary: a null index, and a null dictionary value a row names, are refused in the plain integer
    # column's words
    var long_values: List[Int] = [5, 6]
    var longs = _Column(108, 2, 0, _i64(long_values), List[UInt8]())
    var null_index: List[Int] = [0, 1]
    var null_index_validity: List[UInt8] = [UInt8(0b01)]  # row 1 is null
    var by_index = _Column(99, 2, 0, _i8(null_index), null_index_validity^)
    _encode(by_index, longs)
    require(_refusal_of(by_index, 2).find("missing value in Arrow integer or boolean storage") >= 0,
            "a null index of an integer dictionary is refused as a null of an integer column")
    var holed_validity: List[UInt8] = [UInt8(0b01)]  # value 1 is null
    var holed = _Column(108, 2, 0, _i64(long_values), holed_validity^)
    var names_it: List[Int] = [0, 1]
    var by_value = _Column(99, 2, 0, _i8(names_it), List[UInt8]())
    _encode(by_value, holed)
    require(_refusal_of(by_value, 2).find("missing value in Arrow integer or boolean storage") >= 0,
            "a null value of an integer dictionary is refused as a null of an integer column")
    _ = len(held_a)
    _ = len(held_b)
    _ = reals.array_at()
    _ = column.array_at()
    _ = decoded.array_at()
    _ = longs.array_at()
    _ = by_index.array_at()
    _ = holed.array_at()
    _ = by_value.array_at()


def test_a_sliced_index_array_and_a_dictionary_with_an_offset() raises:
    # the index array is a slice (offset 2: its first two indices, 7, are outside the dictionary and never read) and
    # the dictionary array has an offset of its own (1: its values are 10, 20, 30)
    var long_values: List[Int] = [99, 10, 20, 30]
    var longs = _Column(108, 3, 1, _i64(long_values), List[UInt8]())
    var index: List[Int] = [7, 7, 2, 0, 1]
    var column = _Column(99, 3, 2, _i8(index), List[UInt8]())
    _encode(column, longs)
    var plain: List[Int] = [30, 10, 20]
    var decoded = _Column(108, 3, 0, _i64(plain), List[UInt8]())
    var held_a = List[UInt64]()
    var held_b = List[UInt64]()
    require(_same_array(_one(column, 3, 0, held_a), _one(decoded, 3, 0, held_b)),
            "both offsets honoured: the plain column of the slice")
    _ = len(held_a)
    _ = len(held_b)
    _ = longs.array_at()
    _ = column.array_at()
    _ = decoded.array_at()


def test_two_chunks_with_different_dictionaries_fill_one_column() raises:
    # each chunk carries its own dictionary (pyarrow does not unify them): index 0 is 1 in the first chunk and 5 in
    # the second; the second chunk's indices are uint32
    var first_values: List[Int] = [1, 2]
    var second_values: List[Int] = [5, 6, 7]
    var first_dictionary = _Column(108, 2, 0, _i64(first_values), List[UInt8]())
    var second_dictionary = _Column(108, 3, 0, _i64(second_values), List[UInt8]())
    var first_index: List[Int] = [1, 0]
    var second_index: List[Int] = [2, 2, 0]
    var first = _Column(99, 2, 0, _i8(first_index), List[UInt8]())
    var second = _Column(73, 3, 0, _u32(second_index), List[UInt8]())
    _encode(first, first_dictionary)
    _encode(second, second_dictionary)
    var columns: List[Int] = [0, 0]
    var schemas: List[Int] = [first.schema_at(), second.schema_at()]
    var arrays: List[Int] = [first.array_at(), second.array_at()]
    var piece_rows: List[Int] = [2, 3]
    var held = List[UInt64]()
    var t = _admit(5, 1, columns, schemas, arrays, piece_rows, 0, held)
    var p = _I64P(unsafe_from_address=t.address)
    require(t.rows == 5 and t.dtype == MEMBER_I64 and p[0] == 2 and p[1] == 1 and p[2] == 7 and p[3] == 7
            and p[4] == 5, "each chunk read through its own dictionary, in row order")
    _ = len(held)
    _ = first_dictionary.array_at()
    _ = second_dictionary.array_at()
    _ = first.array_at()
    _ = second.array_at()


def test_a_dictionary_index_outside_its_dictionary_is_refused() raises:
    var long_values: List[Int] = [1, 2]
    var longs = _Column(108, 2, 0, _i64(long_values), List[UInt8]())
    var beyond: List[Int] = [0, 2]
    var above = _Column(99, 2, 0, _i8(beyond), List[UInt8]())
    _encode(above, longs)
    require(_refusal_of(above, 2).find("an index outside its dictionary") >= 0, "index 2 of 2 values is refused")
    var negative: List[Int] = [0, -1]
    var below = _Column(99, 2, 0, _i8(negative), List[UInt8]())
    _encode(below, longs)
    require(_refusal_of(below, 2).find("an index outside its dictionary") >= 0, "index -1 is refused")
    _ = longs.array_at()
    _ = above.array_at()
    _ = below.array_at()


def test_a_dictionary_of_text_or_of_a_temporal_type_is_refused_in_words() raises:
    # only a dictionary of numbers is a number column: a dictionary of text ("u") and one of a temporal type ("tdD",
    # date32) are refused naming the dictionary's value format (their buffers are never read)
    var index: List[Int] = [0, 1]
    var text_values = _Column(117, 2, 0, _words(2, 8), List[UInt8]())  # 'u': utf8
    var text_column = _Column(105, 2, 0, _i32(index), List[UInt8]())  # 'i': int32 indices
    _encode(text_column, text_values)
    require(_refusal_of(text_column, 2).find("(a dictionary of 'u' values)") >= 0,
            "a dictionary of text is refused by its values' format")
    var date_values = _Column(116, 2, 0, _i32(index), List[UInt8]())
    var date_format: List[UInt8] = [116, 100, 68, 0]  # "tdD": date32
    date_values.format = date_format^
    date_values.schema[0] = Int64(Int(date_values.format.unsafe_ptr()))
    var date_column = _Column(105, 2, 0, _i32(index), List[UInt8]())
    _encode(date_column, date_values)
    require(_refusal_of(date_column, 2).find("(a dictionary of 'tdD' values)") >= 0,
            "a dictionary of dates is refused by its values' format")
    _ = text_values.array_at()
    _ = text_column.array_at()
    _ = date_values.array_at()
    _ = date_column.array_at()


def _raw_index(values: List[Int], width: Int) -> List[UInt64]:
    """`values` as `width`-byte native (little-endian) integers, two's complement: an index buffer of any width."""
    var words = _words(len(values), width)
    var p = _U8P(unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(len(values)):  # small-loop(a fixture's values)
        for b in range(width):  # small-loop(the bytes of one index)
            p[i * width + b] = UInt8((values[i] >> (8 * b)) & 255)
    return words^


def test_every_index_width_and_sign_reads_the_plain_column() raises:
    # the eight index types ("c" "C" "s" "S" "i" "I" "l" "L": int8 .. uint64) name the same values
    var letters: List[Int] = [99, 67, 115, 83, 105, 73, 108, 76]
    var sizes: List[Int] = [1, 1, 2, 2, 4, 4, 8, 8]
    var long_values: List[Int] = [10, 20, 30]
    var index: List[Int] = [2, 0, 1]
    var plain: List[Int] = [30, 10, 20]
    var decoded = _Column(108, 3, 0, _i64(plain), List[UInt8]())
    var held_want = List[UInt64]()
    var want = _one(decoded, 3, 0, held_want)
    for which in range(len(letters)):  # small-loop(the eight index types)
        var longs = _Column(108, 3, 0, _i64(long_values), List[UInt8]())
        var column = _Column(letters[which], 3, 0, _raw_index(index, sizes[which]), List[UInt8]())
        _encode(column, longs)
        var held = List[UInt64]()
        var got = _one(column, 3, 0, held)
        require(_same_array(got, want), "indices of format " + String(letters[which]) + ": the plain int64 column")
        _ = len(held)
        _ = longs.array_at()
        _ = column.array_at()
    # an unsigned index is read unsigned: the byte 128 under uint8 names value 128 of 129; under int8 it is -128,
    # outside every dictionary
    var many = List[Int](length=129, fill=7)
    many[128] = 42
    var wide_dictionary = _Column(108, 129, 0, _i64(many), List[UInt8]())
    var high: List[Int] = [128, 0]
    var high_column = _Column(67, 2, 0, _raw_index(high, 1), List[UInt8]())
    _encode(high_column, wide_dictionary)
    var held_high = List[UInt64]()
    var high_got = _one(high_column, 2, 0, held_high)
    var hp = _I64P(unsafe_from_address=high_got.address)
    require(hp[0] == 42 and hp[1] == 7, "a uint8 index of 128 is value 128")
    var signed_column = _Column(99, 2, 0, _raw_index(high, 1), List[UInt8]())
    _encode(signed_column, wide_dictionary)
    require(_refusal_of(signed_column, 2).find("an index outside its dictionary") >= 0,
            "the same byte under int8 indices is -128: refused")
    # a uint64 index of 2^63 is outside every dictionary (never a negative number that wraps into it)
    var huge: List[Int] = [0, -9223372036854775807 - 1]
    var huge_column = _Column(76, 2, 0, _raw_index(huge, 8), List[UInt8]())
    _encode(huge_column, wide_dictionary)
    require(_refusal_of(huge_column, 2).find("an index outside its dictionary") >= 0, "a uint64 index of 2^63 is refused")
    _ = len(held_want)
    _ = decoded.array_at()
    _ = len(held_high)
    _ = wide_dictionary.array_at()
    _ = high_column.array_at()
    _ = signed_column.array_at()
    _ = huge_column.array_at()


def test_an_empty_dictionary_under_null_indices() raises:
    # a dictionary of no values (no values buffer either) whose indices are all null: a floating one is the plain
    # column of nulls (NaN), an integer one is refused as the plain integer column of nulls is; an index that is not
    # null names a value the dictionary does not hold
    var index: List[Int] = [0, 0]
    var real_nulls: List[UInt8] = [UInt8(0)]  # both rows null
    var no_reals = _Column(103, 0, 0, _words(0, 8), List[UInt8]())  # 'g': float64, 0 values
    no_reals.buffers[1] = Int64(0)
    var real_column = _Column(99, 2, 0, _i8(index), real_nulls^)
    _encode(real_column, no_reals)
    var plain: List[Float64] = [0.0, 0.0]
    var plain_nulls: List[UInt8] = [UInt8(0)]
    var decoded = _Column(103, 2, 0, _f64(plain), plain_nulls^)
    var held_a = List[UInt64]()
    var held_b = List[UInt64]()
    var got = _one(real_column, 2, 0, held_a)
    var p = _F64P(unsafe_from_address=got.address)
    require(isnan(p[0]) and isnan(p[1]) and _same_array(got, _one(decoded, 2, 0, held_b)),
            "an empty floating dictionary under null indices: the plain column of nulls")
    var long_nulls: List[UInt8] = [UInt8(0)]
    var no_longs = _Column(108, 0, 0, _words(0, 8), List[UInt8]())
    no_longs.buffers[1] = Int64(0)
    var long_column = _Column(99, 2, 0, _i8(index), long_nulls^)
    _encode(long_column, no_longs)
    require(_refusal_of(long_column, 2).find("missing value in Arrow integer or boolean storage") >= 0,
            "an empty integer dictionary under null indices: refused as nulls of an integer column")
    var named = _Column(99, 2, 0, _i8(index), List[UInt8]())
    _encode(named, no_reals)
    require(_refusal_of(named, 2).find("an index outside its dictionary") >= 0,
            "index 0 of an empty dictionary is refused")
    _ = len(held_a)
    _ = len(held_b)
    _ = no_reals.array_at()
    _ = real_column.array_at()
    _ = decoded.array_at()
    _ = no_longs.array_at()
    _ = long_column.array_at()
    _ = named.array_at()


def test_a_dictionary_offset_moves_its_validity_and_its_bits() raises:
    # the dictionary array's offset counts in its validity bitmap too: values 9, 1, 2 from element 1 (1, 2), the
    # bitmap 0b011 says element 2 (value 1 of the slice) is null. Read without the offset, value 1 would be 2.0
    var real_values: List[Float64] = [9.0, 1.0, 2.0]
    var value_validity: List[UInt8] = [UInt8(0b011)]
    var reals = _Column(103, 2, 1, _f64(real_values), value_validity^)
    var index: List[Int] = [0, 1, 0]
    var column = _Column(99, 3, 0, _i8(index), List[UInt8]())
    _encode(column, reals)
    var plain: List[Float64] = [1.0, 0.0, 1.0]
    var plain_validity: List[UInt8] = [UInt8(0b101)]  # row 1 is null
    var decoded = _Column(103, 3, 0, _f64(plain), plain_validity^)
    var held_a = List[UInt64]()
    var held_b = List[UInt64]()
    var got = _one(column, 3, 0, held_a)
    var p = _F64P(unsafe_from_address=got.address)
    require(p[0] == 1.0 and isnan(p[1]) and p[2] == 1.0 and _same_array(got, _one(decoded, 3, 0, held_b)),
            "a dictionary's offset is added in its validity bitmap")
    # a boolean dictionary's values are bits from its offset: bits 0b010 from bit 1 are true, false
    var flag_words = _words(1, 1)
    flag_words[0] = UInt64(0b010)
    var flags = _Column(98, 2, 1, flag_words^, List[UInt8]())  # 'b': boolean
    var flag_index: List[Int] = [0, 1, 1, 0]
    var flag_column = _Column(99, 4, 0, _i8(flag_index), List[UInt8]())
    _encode(flag_column, flags)
    var plain_words = _words(1, 1)
    plain_words[0] = UInt64(0b1001)
    var flag_decoded = _Column(98, 4, 0, plain_words^, List[UInt8]())
    var held_c = List[UInt64]()
    var held_d = List[UInt64]()
    var flag_got = _one(flag_column, 4, ADMIT_ACCEPT_CORE_REALS, held_c)
    var fp = _I64P(unsafe_from_address=flag_got.address)
    require(fp[0] == 1 and fp[1] == 0 and fp[2] == 0 and fp[3] == 1
            and _same_array(flag_got, _one(flag_decoded, 4, ADMIT_ACCEPT_CORE_REALS, held_d)),
            "a boolean dictionary with an offset: the plain boolean column")
    _ = len(held_a)
    _ = len(held_b)
    _ = len(held_c)
    _ = len(held_d)
    _ = reals.array_at()
    _ = column.array_at()
    _ = decoded.array_at()
    _ = flags.array_at()
    _ = flag_column.array_at()
    _ = flag_decoded.array_at()


def test_a_dictionary_of_a_dictionary_and_a_released_dictionary_are_refused_in_words() raises:
    var long_values: List[Int] = [1, 2]
    var longs = _Column(108, 2, 0, _i64(long_values), List[UInt8]())
    var index: List[Int] = [0, 1]
    # a dictionary whose values are a dictionary again: its values' format is the inner dictionary's INDICES', never
    # the column's numbers
    var middle = _Column(99, 2, 0, _i8(index), List[UInt8]())
    _encode(middle, longs)
    var outer = _Column(99, 2, 0, _i8(index), List[UInt8]())
    _encode(outer, middle)
    require(_refusal_of(outer, 2).find("whose values are a dictionary again") >= 0,
            "a dictionary of a dictionary is refused in words")
    # the dictionary's own ArrowArray and ArrowSchema are exports: released (release word 0), nothing of them is read
    var column = _Column(99, 2, 0, _i8(index), List[UInt8]())
    _encode(column, longs)
    require(_refusal_of(column, 2).byte_length() == 0, "admitted while its dictionary is not released")
    longs.array[8] = Int64(0)
    require(_refusal_of(column, 2).find("Arrow dictionary is already released") >= 0,
            "a released dictionary array is refused")
    longs.array[8] = Int64(1)
    longs.schema[7] = Int64(0)
    require(_refusal_of(column, 2).find("Arrow dictionary is already released") >= 0,
            "a released dictionary schema is refused")
    _ = longs.array_at()
    _ = middle.array_at()
    _ = outer.array_at()
    _ = column.array_at()


def test_a_float32_only_reader_gets_float32() raises:
    var values: List[Int] = [1, 2]
    var column = _Column(108, 2, 0, _i64(values), List[UInt8]())
    var held = List[UInt64]()
    var t = _one(column, 2, 1 << MEMBER_F32, held)
    var p = _F32P(unsafe_from_address=t.address)
    require(t.dtype == MEMBER_F32 and p[0] == 1.0 and p[1] == 2.0, "int64 written float32 for a float32-only reader")
    _ = len(held)
    _ = column.array_at()


def test_a_y_reader_writes_uint8_as_int64_and_keeps_its_label_dtype() raises:
    # lane caps2-core: capi `_strided_in`'s table y (accept ADMIT_ACCEPT_CORE_REALS): a uint8 label column is written
    # int64 and its source stays uint8, the label dtype a classifier answers in (`held.y_source`)
    var values: List[Int] = [3, 0, 255]
    var words = _words(3, 1)
    var p8 = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(3):  # small-loop(a fixture's values)
        p8[i] = UInt8(values[i])
    var column = _Column(67, 3, 0, words^, List[UInt8]())  # 'C': uint8
    var held = List[UInt64]()
    var t = _one(column, 3, ADMIT_ACCEPT_CORE_REALS, held)
    require(t.dtype == MEMBER_I64 and t.source == MEMBER_U8, "uint8 labels written int64, their source uint8")
    var p = _I64P(unsafe_from_address=t.address)
    require(p[0] == 3 and p[1] == 0 and p[2] == 255, "the uint8 values")
    _ = len(held)
    _ = column.array_at()


def test_a_boolean_column_is_read_from_its_bits() raises:
    # a bit-packed Arrow boolean y (format "b"): rows 0 and 2 set; written int64, its source bool
    var words = _words(1, 1)
    words[0] = UInt64(0b101)
    var column = _Column(98, 3, 0, words^, List[UInt8]())  # 'b': boolean
    var held = List[UInt64]()
    var t = _one(column, 3, ADMIT_ACCEPT_CORE_REALS, held)
    var p = _I64P(unsafe_from_address=t.address)
    require(t.dtype == MEMBER_I64 and t.source == MEMBER_BOOL, "booleans written int64, their source bool")
    require(p[0] == 1 and p[1] == 0 and p[2] == 1, "the bits in row order")
    _ = len(held)
    _ = column.array_at()


def test_a_weights_reader_gets_float64_from_integers() raises:
    # lane caps2-core: capi `_strided_in`'s table sample_weight (accept ADMIT_ACCEPT_FLOATS): an int32 column is
    # written float64, the first of the weights' two dtypes (no second cast)
    var values: List[Int] = [1, 4]
    var column = _Column(105, 2, 0, _i32(values), List[UInt8]())  # 'i': int32
    var held = List[UInt64]()
    var t = _one(column, 2, ADMIT_ACCEPT_FLOATS, held)
    var p = _F64P(unsafe_from_address=t.address)
    require(t.dtype == MEMBER_F64 and t.cols == 1 and p[0] == 1.0 and p[1] == 4.0, "int32 weights written float64")
    _ = len(held)
    _ = column.array_at()


def test_an_empty_y_table_keeps_an_address() raises:
    # a table of 0 rows is admitted as a given EMPTY y (capi `_strided_in`: a non-zero address with 0 rows), never NULL
    var column = _Column(108, 0, 0, _words(0, 8), List[UInt8]())
    var held = List[UInt64]()
    var t = _one(column, 0, ADMIT_ACCEPT_CORE_REALS, held)
    require(t.rows == 0 and t.address != 0, "an empty table keeps a non-zero address")
    _ = len(held)
    _ = column.array_at()


def _table_of(column: _Column, rows: Int, mut pieces: List[Int64], mut table: List[Int64]) -> Int:
    """One ARROW piece's mojolearn_table (its words in the caller's two lists, kept alive by the caller)."""
    pieces = List[Int64](length=12, fill=Int64(0))
    pieces[0] = Int64(ARROW_TABLE_COLUMN_ARROW)
    pieces[2] = Int64(rows)
    pieces[4] = Int64(column.array_at())
    pieces[5] = Int64(column.schema_at())
    table = List[Int64](length=6, fill=Int64(0))
    table[0] = Int64(rows)
    table[1] = Int64(1)
    table[2] = Int64(1)
    table[3] = Int64(Int(pieces.unsafe_ptr()))
    return Int(table.unsafe_ptr())


def test_the_sizing_word_of_a_table_y() raises:
    # lane caps2-core (caps2-adapt's finding; capi mojolearn_member_y_word): a fit-output form reads the coming y's dtype
    # word; a table y's word is its columns' kept label dtype (uint8 kept, int32 kept), never the TABLE word's
    # low byte 0 (float32); several columns carry the y-matrix bit
    var u8 = _words(2, 1)
    var u8_column = _Column(67, 2, 0, u8^, List[UInt8]())  # 'C': uint8
    var pieces = List[Int64]()
    var table = List[Int64]()
    var t = _table_of(u8_column, 2, pieces, table)
    require(table_label_word(t, ADMIT_ACCEPT_CORE_REALS) == MEMBER_U8, "uint8 labels keep uint8")
    var i32_values: List[Int] = [1, 2]
    var i32_column = _Column(105, 2, 0, _i32(i32_values), List[UInt8]())  # 'i': int32
    t = _table_of(i32_column, 2, pieces, table)
    # lane interchange: one null-free int32 chunk is read in place where the y reader takes int32 (the strided rule),
    # so its labels keep int32, as a strided int32 y's do (was: written int64)
    require(table_label_word(t, ADMIT_ACCEPT_CORE_REALS) == MEMBER_I32, "int32 labels read in place as int32")
    var f_values: List[Float64] = [1.5, 2.5]
    var f_column = _Column(102, 2, 0, _f32(f_values), List[UInt8]())  # 'f': float32
    t = _table_of(f_column, 2, pieces, table)
    require(table_label_word(t, ADMIT_ACCEPT_CORE_REALS) == MEMBER_F32, "float32 values stay float32")
    var a_values: List[Int] = [1, 2]
    var b_values: List[Int] = [3, 4]
    var a = _Column(108, 2, 0, _i64(a_values), List[UInt8]())
    var b = _Column(108, 2, 0, _i64(b_values), List[UInt8]())
    var two = List[Int64](length=24, fill=Int64(0))
    for p in range(2):  # small-loop(the two pieces)
        two[p * 12] = Int64(ARROW_TABLE_COLUMN_ARROW)
        two[p * 12 + 1] = Int64(p)
        two[p * 12 + 2] = Int64(2)
    two[4] = Int64(a.array_at())
    two[5] = Int64(a.schema_at())
    two[16] = Int64(b.array_at())
    two[17] = Int64(b.schema_at())
    var wide = List[Int64](length=6, fill=Int64(0))
    wide[0] = Int64(2)
    wide[1] = Int64(2)
    wide[2] = Int64(2)
    wide[3] = Int64(Int(two.unsafe_ptr()))
    require(table_label_word(Int(wide.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS) == (MEMBER_I64 | 4096),
            "two int64 columns: an int64 y matrix (MOJOLEARN_LAYOUT_Y_MATRIX)")
    # audit interchange: ONE int32 column in TWO chunks is written (int64) but keeps the int32 label dtype, as one
    # chunk read in place and a strided int32 y do (one rule per input dtype, whatever the chunking)
    var c1_values: List[Int] = [1, 2]
    var c2_values: List[Int] = [3, 4]
    var c1 = _Column(105, 2, 0, _i32(c1_values), List[UInt8]())
    var c2 = _Column(105, 2, 0, _i32(c2_values), List[UInt8]())
    var chunks = List[Int64](length=24, fill=Int64(0))
    for p in range(2):  # small-loop(the two pieces)
        chunks[p * 12] = Int64(ARROW_TABLE_COLUMN_ARROW)
        chunks[p * 12 + 2] = Int64(2)
    chunks[4] = Int64(c1.array_at())
    chunks[5] = Int64(c1.schema_at())
    chunks[16] = Int64(c2.array_at())
    chunks[17] = Int64(c2.schema_at())
    var chunked = List[Int64](length=6, fill=Int64(0))
    chunked[0] = Int64(4)
    chunked[1] = Int64(1)
    chunked[2] = Int64(2)
    chunked[3] = Int64(Int(chunks.unsafe_ptr()))
    require(table_label_word(Int(chunked.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS) == MEMBER_I32,
            "int32 labels in two chunks keep int32")
    _ = len(chunks)
    _ = len(chunked)
    _ = c1.array_at()
    _ = c2.array_at()
    _ = len(pieces)
    _ = len(table)
    _ = len(two)
    _ = len(wide)
    _ = u8_column.array_at()
    _ = i32_column.array_at()
    _ = f_column.array_at()
    _ = a.array_at()
    _ = b.array_at()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
