# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE ARROW ARRAY NATIVE CHECK (lane caps-behind-c, 2026-12-10): core/arrow_table_plan.mojo `table_numeric_array`,
a y, a function's array or a method's declared array given as a `mojolearn_table` of Arrow number columns
(MOJOLEARN_X_TABLE in its dtype word): the old door's pyarrow / Polars array read, behind the C interface.

  one column     an int32 column is a vector, written int64 (source int32, the label dtype a classifier keeps)
  two columns    float32 and int64 promote to float64 (`sequence_promote`), row-major rows x cols
  chunks         two pieces of one column fill its rows in order; an Arrow offset is honoured
  nulls          a null of a floating column is NaN; a null of an integer column is refused (pandas' nullable rule)
  dictionary     a dictionary column is refused by its format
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
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BOOL
from core.admission_array import ADMIT_ACCEPT_CORE_REALS, ADMIT_ACCEPT_FLOATS

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct _Column(Movable):
    """One hand-built Arrow column: its format bytes, ArrowSchema words (9), ArrowArray words (10), its two buffer
    pointers and their storage (validity bitmap, values)."""
    var format: List[UInt8]
    var schema: List[Int64]
    var array: List[Int64]
    var buffers: List[Int64]
    var values: List[UInt64]
    var validity: List[UInt8]

    def __init__(out self, letter: Int, length: Int, offset: Int, var values: List[UInt64], var validity: List[UInt8],
                 dictionary: Bool):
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
        if dictionary:
            self.schema[6] = Int64(1)  # a dictionary's address (never read: refused first)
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
    var column = _Column(105, 3, 0, _i32(values), List[UInt8](), False)  # 'i': int32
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
    var a = _Column(102, 2, 0, _f32(a_values), List[UInt8](), False)  # 'f': float32
    var b = _Column(108, 2, 0, _i64(b_values), List[UInt8](), False)  # 'l': int64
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
    var a = _Column(108, 2, 1, _i64(first), List[UInt8](), False)  # rows 1 .. 2 of its buffer (offset 1)
    var b = _Column(108, 1, 0, _i64(second), List[UInt8](), False)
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
    var column = _Column(102, 3, 0, _f32(values), validity^, False)
    var held = List[UInt64]()
    var t = _one(column, 3, 0, held)
    var p = _F32P(unsafe_from_address=t.address)
    require(t.dtype == MEMBER_F32 and p[0] == 1.0 and isnan(p[1]) and p[2] == 3.0, "the null is NaN, float32 kept")
    _ = len(held)
    _ = column.array_at()


def test_a_null_of_an_integer_column_is_refused() raises:
    var values: List[Int] = [1, 2]
    var validity: List[UInt8] = [UInt8(0b01)]  # row 1 is null
    var column = _Column(108, 2, 0, _i64(values), validity^, False)
    var held = List[UInt64]()
    var refused = False
    try:
        _ = _one(column, 2, 0, held)
    except e:
        refused = String(e).find("missing value in Arrow integer or boolean storage") >= 0
    require(refused, "a null in an integer column is refused in words")
    _ = column.array_at()


def test_a_dictionary_column_is_refused() raises:
    var values: List[Int] = [0, 1]
    var column = _Column(105, 2, 0, _i32(values), List[UInt8](), True)
    var held = List[UInt64]()
    var refused = False
    try:
        _ = _one(column, 2, 0, held)
    except e:
        refused = String(e).find("(a dictionary)") >= 0
    require(refused, "a dictionary column is refused by its format")
    _ = column.array_at()


def test_a_float32_only_reader_gets_float32() raises:
    var values: List[Int] = [1, 2]
    var column = _Column(108, 2, 0, _i64(values), List[UInt8](), False)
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
    var column = _Column(67, 3, 0, words^, List[UInt8](), False)  # 'C': uint8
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
    var column = _Column(98, 3, 0, words^, List[UInt8](), False)  # 'b': boolean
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
    var column = _Column(105, 2, 0, _i32(values), List[UInt8](), False)  # 'i': int32
    var held = List[UInt64]()
    var t = _one(column, 2, ADMIT_ACCEPT_FLOATS, held)
    var p = _F64P(unsafe_from_address=t.address)
    require(t.dtype == MEMBER_F64 and t.cols == 1 and p[0] == 1.0 and p[1] == 4.0, "int32 weights written float64")
    _ = len(held)
    _ = column.array_at()


def test_an_empty_y_table_keeps_an_address() raises:
    # a table of 0 rows is admitted as a given EMPTY y (capi `_strided_in`: a non-zero address with 0 rows), never NULL
    var column = _Column(108, 0, 0, _words(0, 8), List[UInt8](), False)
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
    var u8_column = _Column(67, 2, 0, u8^, List[UInt8](), False)  # 'C': uint8
    var pieces = List[Int64]()
    var table = List[Int64]()
    var t = _table_of(u8_column, 2, pieces, table)
    require(table_label_word(t, ADMIT_ACCEPT_CORE_REALS) == MEMBER_U8, "uint8 labels keep uint8")
    var i32_values: List[Int] = [1, 2]
    var i32_column = _Column(105, 2, 0, _i32(i32_values), List[UInt8](), False)  # 'i': int32
    t = _table_of(i32_column, 2, pieces, table)
    # lane interchange: one null-free int32 chunk is read in place where the y reader takes int32 (the strided rule),
    # so its labels keep int32, as a strided int32 y's do (was: written int64)
    require(table_label_word(t, ADMIT_ACCEPT_CORE_REALS) == MEMBER_I32, "int32 labels read in place as int32")
    var f_values: List[Float64] = [1.5, 2.5]
    var f_column = _Column(102, 2, 0, _f32(f_values), List[UInt8](), False)  # 'f': float32
    t = _table_of(f_column, 2, pieces, table)
    require(table_label_word(t, ADMIT_ACCEPT_CORE_REALS) == MEMBER_F32, "float32 values stay float32")
    var a_values: List[Int] = [1, 2]
    var b_values: List[Int] = [3, 4]
    var a = _Column(108, 2, 0, _i64(a_values), List[UInt8](), False)
    var b = _Column(108, 2, 0, _i64(b_values), List[UInt8](), False)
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
    var c1 = _Column(105, 2, 0, _i32(c1_values), List[UInt8](), False)
    var c2 = _Column(105, 2, 0, _i32(c2_values), List[UInt8](), False)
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
