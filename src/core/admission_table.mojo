# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TABLE X (lane old-python-core r2 F8, 2026-12-08; capi/mojolearn_core.h MOJOLEARN_X_TABLE).

An X whose columns are not all numbers (text, Python cells, fixed-width text, Arrow string columns, categoricals) is
handed to the C library as ONE borrowed `mojolearn_table` descriptor listing its column PIECES (a chunked column is
several pieces of one feature, in row order). Each piece is one of:

  NUMBERS     a `mojolearn_strided` descriptor of rank 1 (any dtype core/admission_array.mojo admits; R's integer and
              logical columns as their own int32 with ADMIT_STRIDED_INT_NA, NA read as NaN there: lane
              old-python-core r3 NA, no adapter converts them)
  CELLS       per-row cells as their exact kind says (a Python object column, list rows, a pandas object or Python
              string column): one tag byte per row (TABLE_CELL_*), one int64 word per row (an integer's value, a real's
              float64 bits) and the text cells' UTF-8 bytes with rows + 1 int64 offsets
  FIXED_TEXT  a fixed-width text column (numpy U: native UCS4 cells, TABLE_FIXED_UCS4; numpy S: bytes): the address
              of row 0's cell, the cell's bytes and the byte step between rows
  ARROW       one Arrow C data interface array (struct ArrowArray *, struct ArrowSchema *): string ('u'), large_string
              ('U') or a dictionary of those (any integer index): text keys; a boolean, integer or floating column
              or a dictionary of those: numbers, as a NUMBERS piece (a dictionary's row is its value[index])
  CODES       a categorical (pandas Categorical): a `mojolearn_strided` of its signed integer codes (-1 missing) and
              its categories as `count` pieces of their own (NUMBERS, CELLS or ARROW), k rows in all

ADMITTED ONCE, at the C boundary (capi/mojolearn_core_capi.mojo `_strided_in`), before the call's door: into the dense
row-major float32 X every member reads (a number where the column holds one, NaN where it holds text), and, for each
KEYED feature (one with any piece that is not NUMBERS), its category keys (gbdt/data/category_map.mojo: the same key a
cell of the same value got in the old door, bindings/gbdt_category_unpack.mojo) and what would refuse it: as a number
(text in a numeric column) and as a category (an integer outside 2^61, text that is not UTF-8, a cell of no admitted
kind). Which columns are categorical is the estimator's (GradientBoosting's cat_features at fit, its fitted map at a
predict): the Gbdt member reads `MemberCall.x_text` / `x_text_info` and raises the refusal of the role each column has
(`table_refusal`, the old door's words). A refusal that does not depend on the role (an integer outside int64, UCS4
text that is not Unicode, a malformed descriptor) is raised here.
OneHotEncoder, OrdinalEncoder and TargetEncoder read the same keys (lanes w938, w938a; x_prep/encode_texts.mojo): every
column of theirs is categorical, and at a fit they read the texts of the distinct keys back from the table
(`table_column_texts`). A Pipeline hands them to its first step, a FeatureUnion and a ColumnTransformer to each entry
the keys of its own columns (`table_select`); a step that reads numbers refuses a column of texts (`table_numbers`).
A table of numbers hands no keys to any of them.
A LIST OF DOCUMENTS (audit w1095a): for a state that reads one (MEMBER_X_DOCUMENTS: a Pipeline whose first step is a text
vectorizer, a search over such, a FeatureUnion of vectorizers) a table of one column of texts is where each text is and its
bytes (`table_documents`); no text is copied but NumPy's UCS4 cells, written as UTF-8.

CARE: nothing here runs for a caller that does not pass MOJOLEARN_X_TABLE (one bit test at the boundary). For one that
does, every piece's rows run on every worker (host_parallelize over row chunks); the loop over pieces is a driver loop
over the table's structure. No Python is read: the adapter lays its cells out once (its UNPACK).
"""

from std.memory import bitcast, unsafe_memcpy
from core.admission_array import (
    admission_array, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, ADMIT_STRIDED_SWAP, ADMIT_DTYPE_I16, ADMIT_DTYPE_U16,
    ADMIT_DTYPE_U64,
)
from core.admission_array import ADMIT_RANK_2  # lane interchange: a one-buffer Arrow X (`table_call_in`)
from core.admission_array import admission_rank_text  # audit w1095a: a list of texts to a reader of a matrix
from core.arrow_table_plan import arrow_fixed_list_strided, arrow_column_strided  # lane interchange
from core.arrow_table_plan import arrow_span, arrow_buffers  # lane w461 (safe input): one Arrow span and buffers rule
from core.text_utf8 import text_utf8_first_invalid  # the text rule at admission: a text cell checked where it enters
from core.cast_in import cast_f32_bits, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED  # lane interchange: `_arrow_numbers`
from core.classical_cast import classical_f32_bits  # audit interchange: a signed column as a strided int64 X is cast
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_I8, MEMBER_U8, MEMBER_U32
from core.member_abi import MemberCall, MemberMatrix  # lane forms-c: `table_call_in`, the one body of the call's table
from core.member_abi import MEMBER_X_TEXTS  # lane w938a: who takes a column of texts (`table_call_in`)
from core.member_abi import MEMBER_X_DOCUMENTS  # audit w1095a: who reads a list of texts (`table_documents`)
from core.member_csr_x import DocumentRows, member_documents_view
from core.member_abi import MEMBER_X_KINDS  # lane w1085: who reads the columns' kinds (`table_call_in`)
from core.member_families import MEMBER_FAMILY_GBDT, MEMBER_FAMILY_EXPLAIN
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.checked_size import checked_add, checked_mul  # lane w461 (safe input): the table's counts cannot wrap
from core.category_map import (
    CategoryKeyPtr,
    CategoryF32Ptr,
    CATEGORY_KEY_MISSING,
    CATEGORY_TAG_TEXT,
    category_integer_in_range,
    category_key_integer,
    category_key_f64,
    category_key_f32,
    category_key_text,
    category_keys_from_codes,
    category_values_from_codes,
    CATEGORY_CODES_ONE_BASED,
    CATEGORY_CODES_UNSIGNED,
    category_fixed_text,
    category_keys_from_arrow_text,
    category_keys_from_arrow_indices,
    category_values_from_arrow_indices,
    CATEGORY_TEXT_INVALID,
    CATEGORY_TEXT_NOT_A_NUMBER,
    category_code_form_at,
    _arrow_index_at,
    _ucs4_to_utf8,
)

#: or-ed into x_dtype of mojolearn_member_fit / _call / _call_named: x is a `mojolearn_table` (capi MOJOLEARN_X_TABLE)
comptime TABLE_X = 8192
#: the int64 words of a `mojolearn_table`: rows, cols, n_pieces, pieces, flags, reserved
comptime TABLE_WORDS = 6
#: `flags`, audit w1095a: the table's one column was given as a one-dimensional list of texts: documents, which an estimator
#: that reads a matrix refuses as it refuses any one-dimensional X
comptime TABLE_LIST = 1
#: the int64 words of one `mojolearn_column` piece: kind, feature, rows, flags, data, aux, text, offsets, itemsize,
#: stride, count, reserved
comptime TABLE_COLUMN_WORDS = 12
comptime TABLE_COLUMN_NUMBERS = 1
comptime TABLE_COLUMN_CELLS = 2
comptime TABLE_COLUMN_FIXED_TEXT = 3
comptime TABLE_COLUMN_ARROW = 4
comptime TABLE_COLUMN_CODES = 5
#: lane forms-c (2026-12-08): a CODES piece's flags: its codes count from 1 (R's factor: NA_integer_ missing; Julia's
#: CategoricalArray refs: 0 missing): code c is category c - 1 and a code at or below 0 is the missing category.
#: Unsigned codes (uint8 .. uint64: Julia's refs) are taken as their dtype says, with or without it.
#: (gbdt/data/category_map.mojo CATEGORY_CODES_ONE_BASED is the same word)
comptime TABLE_COLUMN_ONE_BASED = 1
#: a FIXED_TEXT piece's flags: native-order UCS4 cells (numpy U; else bytes, numpy S); the cells are in the other byte
#: order (refused in the old door's words)
comptime TABLE_FIXED_UCS4 = 1
comptime TABLE_FIXED_SWAPPED = 2
#: the tag of one CELLS row (the cell's exact kind, as the old door's `_read_cell` admitted it)
comptime TABLE_CELL_NONE = 0       # None: the missing category; not a number
comptime TABLE_CELL_INTEGER = 1    # int, bool, a NumPy integer or bool scalar: its int64 value word
comptime TABLE_CELL_REAL = 2       # float, a NumPy float32 / float64 scalar: its float64 bits
comptime TABLE_CELL_TEXT = 3       # str, numpy.str_ (UTF-8), bytes, numpy.bytes_ (as they are): its offsets
comptime TABLE_CELL_NA = 4         # pandas.NA: the missing category; NaN as a number
comptime TABLE_CELL_WIDE = 5       # an unsigned 64-bit integer at or above 2^63: its own uint64 bits
comptime TABLE_CELL_OVERFLOW = 6   # an integer outside the 64-bit range
comptime TABLE_CELL_BAD_TEXT = 7   # a str that cannot be encoded as UTF-8
comptime TABLE_CELL_OTHER = 8      # a cell of any other kind
#: the words of one keyed feature's info row (`MemberCall.x_text_info`): feature, then (why, row, where) as a
#: number, then (why, row, where) as a category; why 0 = nothing refuses it in that role. Then (lane w938a) the feature
#: AS GIVEN in the caller's table, whatever order or selection of its columns this X is, and 1 when a piece of it is
#: fixed-width text (text in every cell, even one that spells a number), else 0. Then (audit w1070a) 1 when the
#: caller's table gives the column AS A CATEGORICAL, whatever its categories are (a CODES piece: a pandas Categorical,
#: R's factor, Julia's CategoricalArray; or an Arrow dictionary, of text or of numbers: a Polars Categorical / Enum,
#: a pyarrow dictionary; a dictionary of numbers' feature is keyed for this word, and only for a state with
#: MEMBER_X_KINDS), else 0: the column's KIND as the table states it, for whoever reads a column's kind off its dtype
#: (scikit-learn's categorical_features='from_dtype': gbdt/gbdt_member.mojo `_sk_dtype_columns`). After the last keyed
#: feature's row comes ONE word more, the address of the caller's `mojolearn_table` (lane w938: `table_column_texts`
#: reads it)
comptime TABLE_INFO_WORDS = 10
comptime TABLE_INFO_GIVEN = 7
comptime TABLE_INFO_FIXED = 8
comptime TABLE_INFO_CATEGORICAL = 9
comptime TABLE_WHY_NONE = 0
comptime TABLE_WHY_NOT_NUMBER = 1        # a text, None or other cell in a numeric column
comptime TABLE_WHY_TEXT_NOT_NUMBER = 2   # a fixed-width text cell that does not spell a number
comptime TABLE_WHY_ARROW_OUTSIDE = 3     # an Arrow text column outside cat_features
comptime TABLE_WHY_CODES_ARROW = 4       # a Categorical of Arrow text outside cat_features
comptime TABLE_WHY_KEY_RANGE = 5         # an integer category outside -2**61 .. 2**61
comptime TABLE_WHY_KEY_TEXT = 6          # text that cannot be encoded as UTF-8
comptime TABLE_WHY_KEY_OTHER = 7         # a cell of no admitted kind
comptime TABLE_WHY_OVERFLOW = 8          # an integer outside the 64-bit range (either role)
#: where a refused cell is: X[row][feature], or row `row` of the feature's categories
comptime TABLE_WHERE_CELL = 0
comptime TABLE_WHERE_CATEGORIES = 1

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]

# ArrowSchema / ArrowArray words (the Arrow C data interface, stable ABI, 64-bit pointers; as the old door read them,
# bindings/arrow_c_data_unpack.mojo)
comptime _SCHEMA_FORMAT = 0
comptime _SCHEMA_DICTIONARY = 6
comptime _SCHEMA_RELEASE = 7
comptime _ARRAY_LENGTH = 0
comptime _ARRAY_OFFSET = 2
comptime _ARRAY_N_BUFFERS = 3
comptime _ARRAY_BUFFERS = 5
comptime _ARRAY_DICTIONARY = 7
comptime _ARRAY_RELEASE = 8


@fieldwise_init
struct TableAdmitted(Copyable, Movable):
    """A table X admitted into the caller's `held` words: the dense row-major float32 X (`dense`, rows x cols), the
    keys of the `keyed` keyed features (`keys`, keyed x rows uint64) and their info rows (`info`, keyed x
    TABLE_INFO_WORDS int64, then the table's own address); `first_keyed` the lowest keyed feature (-1: none)."""
    var dense: Int
    var keys: Int
    var info: Int
    var rows: Int
    var cols: Int
    var keyed: Int
    var first_keyed: Int


@fieldwise_init
struct _Fail(Copyable, Movable):
    """The first refusal of a piece's rows in each role (why 0: none), its row, and whether the descriptor itself is
    malformed (`bad`)."""
    var num_why: Int
    var num_row: Int
    var key_why: Int
    var key_row: Int
    var bad: Bool


def _cell(name: String, row: Int, feature: Int) -> String:
    """`X[row][feature]`, the old door's `name + _at(r, j)` (built only when a refusal is raised)."""
    return name + "[" + String(row) + "][" + String(feature) + "]"


def table_refusal(name: String, why: Int, row: Int, place: Int, feature: Int) -> String:
    """The refusal text of a keyed feature in the role that refuses it, in the old door's words
    (bindings/gbdt_category_unpack.mojo `_read_cell`, `_fixed_text_array`, `_pandas_frame`); `name` is the argument
    ("X", or "eval_set X" as the old fit door named the held-out X); `place` is TABLE_WHERE_CELL (X[row][feature]) or
    TABLE_WHERE_CATEGORIES (row `row` of the feature's categories)."""
    var at = _cell(name, row, feature)
    if place == TABLE_WHERE_CATEGORIES:
        at = name + " column " + String(feature) + " categories[" + String(row) + "][0]"
    if why == TABLE_WHY_NOT_NUMBER:
        return "TypeError: mojolearn: " + at + " is not a number; only the cat_features columns may hold text or None"
    if why == TABLE_WHY_TEXT_NOT_NUMBER:
        return "ValueError: mojolearn: " + at + " is not a number; only the cat_features columns may hold text"
    if why == TABLE_WHY_ARROW_OUTSIDE:
        return ("TypeError: mojolearn: " + name + " column " + String(feature) + " is an Arrow column outside cat_features; an "
                + "Arrow column is admitted as text of a cat_features column")
    if why == TABLE_WHY_CODES_ARROW:
        return ("TypeError: mojolearn: " + name + " column " + String(feature) + " is a Categorical of Arrow text; only the "
                + "cat_features columns may hold text")
    if why == TABLE_WHY_KEY_RANGE:
        return "ValueError: mojolearn: " + at + " is an integer category outside -2**61 .. 2**61; pass it as text"
    if why == TABLE_WHY_KEY_TEXT:
        return "ValueError: mojolearn: " + at + " is not valid text (it cannot be encoded as UTF-8)"
    if why == TABLE_WHY_KEY_OTHER:
        return ("TypeError: mojolearn: " + at + " is not an int, float, bool, str, bytes, None, pandas.NA or a NumPy "
                + "scalar of those; a categorical cell is admitted by its exact type")
    if why == TABLE_WHY_OVERFLOW:
        return "ValueError: mojolearn: " + at + " is an integer outside the 64-bit range"
    return ("RuntimeError: mojolearn core: " + name + " column " + String(feature) + " refused with an unknown reason "
            + String(why))


def table_family_refusal(feature: Int) -> String:
    """A table with text (or None, Arrow text, a Categorical of text) given to an estimator that reads numbers only
    (every one but the Gbdt member's, an imported CatBoost model and, lane w938, the encoders), or by a Pipeline, a
    FeatureUnion or a ColumnTransformer to a step that does: refused at the boundary, before its door, or before the
    step runs. (Lane caps-behind-c: cells, categories and fixed-width text that are all numbers are read as those numbers
    by every family.)"""
    return ("TypeError: mojolearn: X column " + String(feature) + " holds text, Python cells or categories; this "
            + "estimator takes X as numbers (OneHotEncoder, OrdinalEncoder and TargetEncoder encode a column of texts, "
            + "GradientBoosting takes one named in cat_features)")


def _f32_nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


def _scatter(src: Int, n: Int, dst: Int, stride: Int):
    """`dst[r * stride] = src[r]` (float32), rows across the workers: a piece's column into the dense row-major X."""
    if n <= 0:
        return
    var units = max(1, host_predict_task_count_work(n, n))
    var chunk = host_predict_chunk(n, units)
    var sp = CategoryF32Ptr(unsafe_from_address=src)
    var dp = CategoryF32Ptr(unsafe_from_address=dst)

    def scatter_task(unit: Int) {imm chunk, imm n, imm sp, imm dp, imm stride}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):
            dp[unsafe_offset=r * stride] = sp[unsafe_offset=r]

    host_parallelize(scatter_task, units)


def _fill_nan(n: Int, dst: Int, stride: Int):
    """`dst[r * stride] = NaN` (an Arrow text column's numbers), rows across the workers."""
    if n <= 0:
        return
    var units = max(1, host_predict_task_count_work(n, n))
    var chunk = host_predict_chunk(n, units)
    var dp = CategoryF32Ptr(unsafe_from_address=dst)
    var nan = _f32_nan()

    def fill(unit: Int) {imm chunk, imm n, imm dp, imm stride, imm nan}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):
            dp[unsafe_offset=r * stride] = nan

    host_parallelize(fill, units)


def _numbers(name: String, desc: Int, n: Int, feature: Int, dst: Int, stride: Int, keys: Int) raises:
    """A NUMBERS piece: its values to `dst[r * stride]` as float32 (an integer or float64 through float64 first, the
    old door's pandas promotion of a frame with text columns), and, when `keys` != 0, the key of each float32 value
    (the key a numeric column of a text X got: `category_keys_from_f32`)."""
    var held = List[UInt64]()
    var a = admission_array(desc, ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_1, name + " column " + String(feature), False,
                            False, held)
    if a.rows != n:
        raise Error("ValueError: mojolearn core: " + name + " column " + String(feature) + ": a numbers piece of "
                    + String(a.rows) + " rows where its piece says " + String(n))
    if n <= 0:
        return
    var dtype = a.dtype & 255
    var src = a.address
    var units = max(1, host_predict_task_count_work(n, n * 2))
    var chunk = host_predict_chunk(n, units)
    var dp = CategoryF32Ptr(unsafe_from_address=dst)
    var kp = CategoryKeyPtr(unsafe_from_address=keys)
    var keyed = keys != 0

    def convert(unit: Int) {imm chunk, imm n, imm src, imm dtype, imm dp, imm stride, imm kp, imm keyed}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):
            var v: Float32
            if dtype == MEMBER_F32:
                v = CategoryF32Ptr(unsafe_from_address=src)[unsafe_offset=r]
            elif dtype == MEMBER_F64:
                v = Float32(_F64P(unsafe_from_address=src)[unsafe_offset=r])
            elif dtype == MEMBER_I32:
                v = Float32(Float64(Int(_I32P(unsafe_from_address=src)[unsafe_offset=r])))
            else:
                v = Float32(Float64(Int(_I64P(unsafe_from_address=src)[unsafe_offset=r])))
            dp[unsafe_offset=r * stride] = v
            if keyed:
                kp[unsafe_offset=r] = category_key_f32(v)

    host_parallelize(convert, units)
    _ = len(held)  # a converted copy is read through `src` above


@always_inline
def _cells_rows[no_text: Bool](unit: Int, chunk: Int, n: Int, tp: _U8P, ip: _I64P, up: _U64P, op: _I64P, text: Int,
                               dp: CategoryF32Ptr, stride: Int, kp: CategoryKeyPtr, fp: _IntP, nan: Float32):
    """One task's rows of `_cells`. `no_text` (lane w461a; a compile-time variant chosen once per piece): the text
    bytes are NULL, so a text cell must be empty (its offsets equal); the variant with text bytes makes no test for
    it."""
    var base = unit * 5
    for r in range(unit * chunk, min((unit + 1) * chunk, n)):
        var tag = Int(tp[unsafe_offset=r])
        var num_why = TABLE_WHY_NONE
        var key_why = TABLE_WHY_NONE
        var value = nan
        var key = CATEGORY_KEY_MISSING
        if tag == TABLE_CELL_INTEGER:
            var v = Int(ip[unsafe_offset=r])
            value = Float32(v)
            if category_integer_in_range(v):
                key = category_key_integer(v)
            else:
                key_why = TABLE_WHY_KEY_RANGE
        elif tag == TABLE_CELL_REAL:
            var f = bitcast[DType.float64](up[unsafe_offset=r])
            value = Float32(f)
            key = category_key_f64(f)
        elif tag == TABLE_CELL_TEXT:
            var lo = Int(op[unsafe_offset=r])
            var hi = Int(op[unsafe_offset=r + 1])
            if lo < 0 or hi < lo or (no_text and hi != lo):
                fp[unsafe_offset=base + 4] = 1
            elif text_utf8_first_invalid(text + lo, hi - lo) >= 0:
                # THE TEXT RULE AT ADMISSION (core/text_utf8.mojo): a cell's text is checked as UTF-8 once, here,
                # where it enters; one that is not is refused as TABLE_CELL_BAD_TEXT is (Python's str that cannot
                # be encoded), so the categories the core keeps and answers are valid text and never rescanned
                key_why = TABLE_WHY_KEY_TEXT
            else:
                key = category_key_text(text + lo, hi - lo)
            num_why = TABLE_WHY_NOT_NUMBER
        elif tag == TABLE_CELL_NONE:
            num_why = TABLE_WHY_NOT_NUMBER
        elif tag == TABLE_CELL_NA:
            pass
        elif tag == TABLE_CELL_WIDE:
            # the unsigned value's own 64 bits: the core rounds it to the nearest float64 (was: each adapter made
            # that double itself, Python's float(), Julia's Float64(), MATLAB's double())
            var f = up[unsafe_offset=r].cast[DType.float64]()
            value = Float32(f)
            key_why = TABLE_WHY_KEY_RANGE
        elif tag == TABLE_CELL_OVERFLOW:
            num_why = TABLE_WHY_OVERFLOW
            key_why = TABLE_WHY_OVERFLOW
        elif tag == TABLE_CELL_BAD_TEXT:
            num_why = TABLE_WHY_NOT_NUMBER
            key_why = TABLE_WHY_KEY_TEXT
        elif tag == TABLE_CELL_OTHER:
            num_why = TABLE_WHY_NOT_NUMBER
            key_why = TABLE_WHY_KEY_OTHER
        else:
            fp[unsafe_offset=base + 4] = 1
        dp[unsafe_offset=r * stride] = value
        kp[unsafe_offset=r] = key
        if num_why != TABLE_WHY_NONE and fp[unsafe_offset=base + 1] == 0:
            fp[unsafe_offset=base] = r
            fp[unsafe_offset=base + 1] = num_why
        if key_why != TABLE_WHY_NONE and fp[unsafe_offset=base + 3] == 0:
            fp[unsafe_offset=base + 2] = r
            fp[unsafe_offset=base + 3] = key_why


def _cells(tags: Int, values: Int, text: Int, offsets: Int, n: Int, dst: Int, stride: Int, keys: Int) -> _Fail:
    """A CELLS piece (or a Categorical's cell categories): each row's number to `dst[r * stride]` (NaN for text and
    missing cells) and its key to `keys[r]`, as the old door's `_read_cell` read the same cell, rows across the
    workers; the first row refused in each role (the old door read in row order, so the lowest row wins)."""
    if n <= 0:
        return _Fail(0, -1, 0, -1, False)
    if tags == 0 or values == 0 or offsets == 0:
        # lane w461 (safe input): a cells piece of rows lends its tags, words and offsets (every adapter does); a NULL
        # among them is the piece's malformed-descriptor refusal (`bad`), once per piece, before any row is read
        return _Fail(0, -1, 0, -1, True)
    var units = max(1, host_predict_task_count_work(n, n * 8))
    var chunk = host_predict_chunk(n, units)
    # per task: number row, number why, key row, key why, bad
    var fails = List[Int](length=units * 5, fill=0)
    var fp = _IntP(unsafe_from_address=Int(fails.unsafe_ptr()))
    var tp = _U8P(unsafe_from_address=tags)
    var ip = _I64P(unsafe_from_address=values)
    var up = _U64P(unsafe_from_address=values)
    var op = _I64P(unsafe_from_address=offsets)
    var dp = CategoryF32Ptr(unsafe_from_address=dst)
    var kp = CategoryKeyPtr(unsafe_from_address=keys)
    var nan = _f32_nan()

    def cells_task(unit: Int) {imm chunk, imm n, imm tp, imm ip, imm up, imm op, imm text, imm dp, imm stride, imm kp, imm fp, imm nan}:
        _cells_rows[False](unit, chunk, n, tp, ip, up, op, text, dp, stride, kp, fp, nan)

    def cells_task_no_text(unit: Int) {imm chunk, imm n, imm tp, imm ip, imm up, imm op, imm dp, imm stride, imm kp, imm fp, imm nan}:
        _cells_rows[True](unit, chunk, n, tp, ip, up, op, 0, dp, stride, kp, fp, nan)

    # lane w461a (safe input): NULL text bytes hold only empty text cells; which rows variant runs is chosen once
    # here, so the served rows (text bytes given) make no test for it (lane w461 had one Bool test a text cell)
    if text == 0:
        host_parallelize(cells_task_no_text, units)
    else:
        host_parallelize(cells_task, units)
    var out = _Fail(0, -1, 0, -1, False)
    for u in range(units):  # driver-loop: over the tasks, in row order (the first refusal of each role wins)
        if out.num_why == 0 and fails[u * 5 + 1] != 0:
            out.num_why = fails[u * 5 + 1]
            out.num_row = fails[u * 5]
        if out.key_why == 0 and fails[u * 5 + 3] != 0:
            out.key_why = fails[u * 5 + 3]
            out.key_row = fails[u * 5 + 2]
        if fails[u * 5 + 4] != 0:
            out.bad = True
    _ = len(fails)
    return out^


def _byte_text(address: Int) -> String:
    """An Arrow format string for a refusal (at most 16 printable ASCII bytes)."""
    var out = String()
    if address == 0:
        return out^
    var p = _U8P(unsafe_from_address=address)
    for i in range(16):  # small-loop(an Arrow format string): bounded by 16 bytes
        var c = Int(p[unsafe_offset=i])
        if c == 0:
            break
        if c >= 32 and c < 127:
            out += chr(c)
        else:
            out += "?"
    return out^


def _arrow_type_name(format: String) -> String:
    """Arrow's own array class of a one-character format (pyarrow names its Python classes the same), for a refusal
    by name (the old door named the chunk's pyarrow class); "" for any other format."""
    if format == "n":
        return "NullArray"
    if format == "b":
        return "BooleanArray"
    if format == "c":
        return "Int8Array"
    if format == "C":
        return "UInt8Array"
    if format == "s":
        return "Int16Array"
    if format == "S":
        return "UInt16Array"
    if format == "i":
        return "Int32Array"
    if format == "I":
        return "UInt32Array"
    if format == "l":
        return "Int64Array"
    if format == "L":
        return "UInt64Array"
    if format == "e":
        return "HalfFloatArray"
    if format == "f":
        return "FloatArray"
    if format == "g":
        return "DoubleArray"
    if format == "z":
        return "BinaryArray"
    if format == "Z":
        return "LargeBinaryArray"
    return String()


def _format_text_kind(address: Int, mut wide: Bool) -> Bool:
    """Whether an Arrow format string is "u" (utf8) or "U" (large utf8); `wide` is set for "U"."""
    if address == 0:
        return False
    var p = _U8P(unsafe_from_address=address)
    var c = Int(p[unsafe_offset=0])
    if c == 0 or Int(p[unsafe_offset=1]) != 0:
        return False
    if c == 117:  # 'u'
        wide = False
        return True
    if c == 85:  # 'U'
        wide = True
        return True
    return False


def _format_index(address: Int, mut signed: Bool) -> Int:
    """The byte width of an Arrow integer format of one character ("c" "s" "i" "l" signed, "C" "S" "I" "L"
    unsigned), or 0."""
    if address == 0:
        return 0
    var p = _U8P(unsafe_from_address=address)
    var c = Int(p[unsafe_offset=0])
    if c == 0 or Int(p[unsafe_offset=1]) != 0:
        return 0
    signed = c >= 97
    if c == 99 or c == 67:  # 'c' 'C'
        return 1
    if c == 115 or c == 83:  # 's' 'S'
        return 2
    if c == 105 or c == 73:  # 'i' 'I'
        return 4
    if c == 108 or c == 76:  # 'l' 'L'
        return 8
    return 0


def _arrow_text_buffers(array: Int, what: String, mut validity: Int, mut offsets: Int, mut data: Int) raises:
    """The three buffers of a string / large_string ArrowArray (the old door's `_text_buffers`, its words)."""
    var a = _I64P(unsafe_from_address=array)
    if Int(a[unsafe_offset=_ARRAY_N_BUFFERS]) != 3:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow string array with "
                    + String(Int(a[unsafe_offset=_ARRAY_N_BUFFERS])) + " buffers (3 expected)")
    var buffers = arrow_buffers(a, what)
    validity = Int(buffers[unsafe_offset=0])
    offsets = Int(buffers[unsafe_offset=1])
    data = Int(buffers[unsafe_offset=2])
    if offsets == 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow string array without offsets")


#: audit doors-data K (ADDITIONS, P6): the numeric Arrow formats a table column is read from as numbers (a pandas
#: ArrowDtype int / uint / float / bool column, which the old door read; was refused as "an Arrow column of Int64Array")
comptime _ARROW_SIGNED = 1
comptime _ARROW_UNSIGNED = 2
comptime _ARROW_F16 = 3
comptime _ARROW_F32 = 4
comptime _ARROW_F64 = 5
comptime _ARROW_BOOL = 6


def _arrow_is_dictionary(schema: Int) -> Bool:
    """(audit w1070a) Whether an ARROW piece's schema is a dictionary's (a categorical column as its table states it:
    a Polars Categorical / Enum, a pyarrow dictionary, of text or of numbers). False for no schema. One word read."""
    if schema == 0:
        return False
    return Int(_I64P(unsafe_from_address=schema)[unsafe_offset=_SCHEMA_DICTIONARY]) != 0


def _arrow_number_kind(schema: Int, mut width: Int) -> Int:
    """The number kind of the VALUES of an Arrow column (`width` their bytes; a bool's 0: bit packed), 0 for any
    other (text, a nested type): a plain column's own one-character primitive format, and for a DICTIONARY array (a
    pandas / pyarrow / Polars dictionary-encoded column) the format of its dictionary's values. A dictionary's own
    format is its INDICES' integer type ("c" int8 ...) and is never the column's values: a dictionary of numbers is
    the number column it encodes (`_arrow_numbers` reads value[index]), a dictionary of text is keyed (`_arrow`), a
    dictionary of anything else is 0 and refused in words there. (A dictionary was once read as a number column of
    its indices: wrong numbers, and the column was never keyed.) One look at the schema per piece: one word for a
    plain column, the dictionary's format too for a dictionary."""
    if schema == 0:
        return 0
    var s = _I64P(unsafe_from_address=schema)
    var dictionary = Int(s[unsafe_offset=_SCHEMA_DICTIONARY])
    if dictionary == 0:
        return _format_number_kind(Int(s[unsafe_offset=_SCHEMA_FORMAT]), width)
    var index_signed = False
    if _format_index(Int(s[unsafe_offset=_SCHEMA_FORMAT]), index_signed) == 0:
        return 0
    var ds = _I64P(unsafe_from_address=dictionary)
    if Int(ds[unsafe_offset=_SCHEMA_DICTIONARY]) != 0:
        return 0  # a dictionary whose values are a dictionary again: refused in words (`_arrow`)
    return _format_number_kind(Int(ds[unsafe_offset=_SCHEMA_FORMAT]), width)


def _format_number_kind(address: Int, mut width: Int) -> Int:
    """The number kind of a one-character primitive Arrow format string (`width` its bytes; a bool's 0: bit packed),
    0 for any other format."""
    if address == 0:
        return 0
    var p = _U8P(unsafe_from_address=address)
    var c = Int(p[unsafe_offset=0])
    if c == 0 or Int(p[unsafe_offset=1]) != 0:
        return 0
    var signed = False
    var bytes = _format_index(address, signed)
    if bytes > 0:
        width = bytes
        return _ARROW_SIGNED if signed else _ARROW_UNSIGNED
    if c == 101:  # 'e'
        width = 2
        return _ARROW_F16
    if c == 102:  # 'f'
        width = 4
        return _ARROW_F32
    if c == 103:  # 'g'
        width = 8
        return _ARROW_F64
    if c == 98:  # 'b'
        width = 0
        return _ARROW_BOOL
    return 0


def _arrow_numbers(name: String, array: Int, schema: Int, n: Int, feature: Int, dst: Int, stride: Int,
                   keys: Int) raises:
    """A numeric ARROW piece (audit doors-data K: the old door read an Arrow-backed pandas number column): its values
    to `dst[r * stride]` as float32 (an integer through float64 first, as a NUMBERS piece), a null (validity bit 0) as
    NaN, and, when `keys` != 0, each value's key (`category_key_f32`, as `_numbers`). Rows across the workers.

    A DICTIONARY of numbers (`_arrow_number_kind`) is the number column it encodes: row r is dictionary value
    [index r]. Its k dictionary values are converted ONCE by the same conversion as a plain column's
    (`_arrow_number_values`: one cast rule per input dtype, a null dictionary value NaN), then every row's index is
    mapped across the workers (`category_values_from_arrow_indices`: a null index NaN, an index outside 0 .. k-1
    refused in its words). So the column's numbers and keys are those of the plain (decoded) column."""
    var what = name + " column " + String(feature)
    if array == 0:
        raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece needs its ArrowArray (data) and its "
                    + "ArrowSchema (aux)")
    var s = _I64P(unsafe_from_address=schema)
    var a = _I64P(unsafe_from_address=array)
    if Int(s[unsafe_offset=_SCHEMA_RELEASE]) == 0 or Int(a[unsafe_offset=_ARRAY_RELEASE]) == 0:
        raise Error("TypeError: mojolearn: " + what + "'s Arrow export is already released")
    var rows = Int(a[unsafe_offset=_ARRAY_LENGTH])
    var offset = Int(a[unsafe_offset=_ARRAY_OFFSET])
    if rows < 0 or offset < 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow array of negative length or offset")
    if rows != n:
        raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece of " + String(rows)
                    + " rows where its piece says " + String(n))
    arrow_span(offset, n)  # lane w461: once per piece
    var width = 0
    var kind = _arrow_number_kind(schema, width)
    if Int(s[unsafe_offset=_SCHEMA_DICTIONARY]) != 0:
        # (one word of the schema, once per piece; a plain column goes on below as before)
        var index_signed = False
        var index_size = _format_index(Int(s[unsafe_offset=_SCHEMA_FORMAT]), index_signed)
        var dict_array = Int(a[unsafe_offset=_ARRAY_DICTIONARY])
        if dict_array == 0:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array without its dictionary")
        if Int(a[unsafe_offset=_ARRAY_N_BUFFERS]) != 2:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array with "
                        + String(Int(a[unsafe_offset=_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
        var index_buffers = arrow_buffers(a, what)
        var index_validity = Int(index_buffers[unsafe_offset=0])
        var indices = Int(index_buffers[unsafe_offset=1])
        if indices == 0 and n > 0:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array without indices")
        var da = _I64P(unsafe_from_address=dict_array)
        # the dictionary's own two structs are exports too: a released one (release word 0) holds no buffers to read
        var ds = _I64P(unsafe_from_address=Int(s[unsafe_offset=_SCHEMA_DICTIONARY]))
        if Int(ds[unsafe_offset=_SCHEMA_RELEASE]) == 0 or Int(da[unsafe_offset=_ARRAY_RELEASE]) == 0:
            raise Error("TypeError: mojolearn: " + what + "'s Arrow dictionary is already released")
        var dict_rows = Int(da[unsafe_offset=_ARRAY_LENGTH])
        var dict_offset = Int(da[unsafe_offset=_ARRAY_OFFSET])
        if dict_rows < 0 or dict_offset < 0:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary of negative length or offset")
        arrow_span(dict_offset, dict_rows)  # lane w461: once per dictionary
        if Int(da[unsafe_offset=_ARRAY_N_BUFFERS]) != 2:
            raise Error("TypeError: mojolearn: " + what + " dictionary is an Arrow number array with "
                        + String(Int(da[unsafe_offset=_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
        var dict_buffers = arrow_buffers(da, what)
        var dict_validity = Int(dict_buffers[unsafe_offset=0])
        var dict_values = Int(dict_buffers[unsafe_offset=1])
        if dict_values == 0 and dict_rows > 0:
            raise Error("TypeError: mojolearn: " + what + " dictionary is an Arrow number array without its values "
                        + "buffer")
        if n <= 0:
            return
        # the k dictionary values converted once (k items, on every worker), then every row's index mapped
        var table = List[Float32](length=max(dict_rows, 1), fill=_f32_nan())
        var table_at = Int(table.unsafe_ptr())
        _arrow_number_values(dict_validity, dict_values, dict_offset, kind, width, dict_rows, table_at, 1, 0)
        category_values_from_arrow_indices(index_validity, indices, index_size, index_signed, offset, n,
                                           CategoryF32Ptr(unsafe_from_address=table_at), dict_rows, dst, stride,
                                           keys)
        _ = len(table)  # read through `table_at` up to here
        return
    if Int(a[unsafe_offset=_ARRAY_N_BUFFERS]) != 2:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow number array with "
                    + String(Int(a[unsafe_offset=_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
    var buffers = arrow_buffers(a, what)
    var validity = Int(buffers[unsafe_offset=0])
    var values = Int(buffers[unsafe_offset=1])
    if values == 0 and n > 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow number array without its values buffer")
    _arrow_number_values(validity, values, offset, kind, width, n, dst, stride, keys)


def _arrow_number_values(validity: Int, values: Int, offset: Int, kind: Int, width: Int, n: Int, dst: Int,
                         stride: Int, keys: Int):
    """THE ONE CONVERSION of Arrow number values (`kind` _ARROW_*, `width` bytes): elements `offset` .. `offset + n`
    of the values buffer to `dst[r * stride]` as float32, a null (validity bit 0) NaN, and, when `keys` != 0, each
    value's key. A plain number column's rows and a dictionary's k values both go through here (one cast rule per
    input dtype, whatever carries it). Rows across the workers."""
    if n <= 0:
        return
    var units = max(1, host_predict_task_count_work(n, n * 2))
    var chunk = host_predict_chunk(n, units)
    var dp = CategoryF32Ptr(unsafe_from_address=dst)
    var kp = CategoryKeyPtr(unsafe_from_address=keys)
    var keyed = keys != 0

    def convert(unit: Int) {imm chunk, imm n, imm values, imm validity, imm offset, imm kind, imm width, imm dp,
                            imm stride, imm kp, imm keyed}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native input marshaling: this task's rows
            var at = offset + r
            var v: Float32
            if validity != 0 and ((Int(_U8P(unsafe_from_address=validity)[unsafe_offset=at >> 3]) >> (at & 7)) & 1) == 0:
                v = _f32_nan()  # a null
            elif kind == _ARROW_BOOL:
                v = Float32(1.0) if ((Int(_U8P(unsafe_from_address=values)[unsafe_offset=at >> 3]) >> (at & 7)) & 1) != 0 else Float32(0.0)
            elif kind == _ARROW_F32:
                v = CategoryF32Ptr(unsafe_from_address=values)[unsafe_offset=at]
            elif kind == _ARROW_F64:
                v = Float32(_F64P(unsafe_from_address=values)[unsafe_offset=at])
            elif kind == _ARROW_F16:
                v = Float32(MutPointer[Float16, MutUntrackedOrigin](unsafe_from_address=values)[unsafe_offset=at])
            elif kind == _ARROW_SIGNED:
                # audit interchange (one rule per input dtype, whatever the container): a SIGNED integer column is
                # rounded as a strided int64 / int32 X is: that X is taken by pointer (ADMIT_ACCEPT_CORE_REALS) and
                # cast by the member's classical float32 words (core/member_host_door.mojo `member_host_cast` ->
                # core/admitted_input.mojo -> core/classical_cast.mojo `classical_f32_bits`: through float64, the
                # rounding kept with integer logic). The lane's single rounding (`cast_f32_bits`) made a table X
                # differ from the strided X above 2^53, where the two agreed before; restored here, no bits change
                var w = Int64(0)
                if width == 1:
                    w = Int64(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=values)[unsafe_offset=at])
                elif width == 2:
                    w = Int64(MutPointer[Int16, MutUntrackedOrigin](unsafe_from_address=values)[unsafe_offset=at])
                elif width == 4:
                    w = Int64(_I32P(unsafe_from_address=values)[unsafe_offset=at])
                else:
                    w = _I64P(unsafe_from_address=values)[unsafe_offset=at]
                v = bitcast[DType.float32](classical_f32_bits(bitcast[DType.uint64](w), CAST_KIND_SIGNED, 8))
            else:
                var u = UInt64(0)
                if width == 1:
                    u = UInt64(_U8P(unsafe_from_address=values)[unsafe_offset=at])
                elif width == 2:
                    u = UInt64(MutPointer[UInt16, MutUntrackedOrigin](unsafe_from_address=values)[unsafe_offset=at])
                elif width == 4:
                    u = UInt64(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=values)[unsafe_offset=at])
                else:
                    u = _U64P(unsafe_from_address=values)[unsafe_offset=at]
                # lane interchange (bits change, uint64 above 2^53 only): rounded ONCE (`cast_f32_bits`), as a strided
                # uint64 X is (not a core real: converted to float32 by core/admission_array.mojo `_real_word`); was
                # twice, through float64. (A uint64 above 2^63 is served here as before; the strided X refuses it.)
                v = bitcast[DType.float32](cast_f32_bits(u, CAST_KIND_UNSIGNED, 8))
            dp[unsafe_offset=r * stride] = v
            if keyed:
                kp[unsafe_offset=r] = category_key_f32(v)

    host_parallelize(convert, units)


def _arrow(name: String, array: Int, schema: Int, n: Int, feature: Int, keys: Int) raises:
    """An ARROW piece: the key of each element to `keys[r]` (a string / large_string element its text key, a null
    the missing key; a dictionary array's values keyed once, then every index mapped), rows across the workers. The
    old door's admission of the chunk (bindings/arrow_c_data_unpack.mojo `arrow_text_pieces`), its words."""
    var what = name + " column " + String(feature)
    if array == 0 or schema == 0:
        raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece needs its ArrowArray (data) and its "
                    + "ArrowSchema (aux)")
    var s = _I64P(unsafe_from_address=schema)
    var a = _I64P(unsafe_from_address=array)
    if Int(s[unsafe_offset=_SCHEMA_RELEASE]) == 0 or Int(a[unsafe_offset=_ARRAY_RELEASE]) == 0:
        raise Error("TypeError: mojolearn: " + what + "'s Arrow export is already released")
    var rows = Int(a[unsafe_offset=_ARRAY_LENGTH])
    var offset = Int(a[unsafe_offset=_ARRAY_OFFSET])
    if rows < 0 or offset < 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow array of negative length or offset")
    if rows != n:
        raise Error("ValueError: mojolearn core: " + what + ": an Arrow piece of " + String(rows)
                    + " rows where its piece says " + String(n))
    arrow_span(offset, n)  # lane w461: once per piece
    var kp = CategoryKeyPtr(unsafe_from_address=keys)
    var wide = False
    var validity = 0
    var offsets = 0
    var data = 0
    if _format_text_kind(Int(s[unsafe_offset=_SCHEMA_FORMAT]), wide):
        _arrow_text_buffers(array, what, validity, offsets, data)
        category_keys_from_arrow_text(validity, offsets, data, wide, offset, n, kp)
        return
    var signed = False
    var index_size = _format_index(Int(s[unsafe_offset=_SCHEMA_FORMAT]), signed)
    var dict_schema = Int(s[unsafe_offset=_SCHEMA_DICTIONARY])
    var dict_array = Int(a[unsafe_offset=_ARRAY_DICTIONARY])
    if index_size == 0 or dict_schema == 0 or dict_array == 0:
        var format = _byte_text(Int(s[unsafe_offset=_SCHEMA_FORMAT]))
        var name = _arrow_type_name(format)
        if name.byte_length() > 0:
            raise Error("TypeError: mojolearn: " + what + " is an Arrow column of " + name + " (format '" + format
                        + "'); an Arrow column is admitted as numbers, string, large_string or a dictionary of those")
        raise Error("TypeError: mojolearn: " + what + " is an Arrow array of format '" + format + "'; an Arrow "
                    + "column is admitted as numbers, string ('u'), large_string ('U') or a dictionary of those")
    var ds = _I64P(unsafe_from_address=dict_schema)
    var dict_wide = False
    if Int(ds[unsafe_offset=_SCHEMA_DICTIONARY]) != 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary whose values are a dictionary again; "
                    + "its values are admitted as string ('u'), large_string ('U') or numbers")
    if not _format_text_kind(Int(ds[unsafe_offset=_SCHEMA_FORMAT]), dict_wide):
        # (a dictionary of numbers never comes here: `_arrow_number_kind` sends it to `_arrow_numbers`)
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary of format '"
                    + _byte_text(Int(ds[unsafe_offset=_SCHEMA_FORMAT])) + "' values; its values are admitted as string ('u'), "
                    + "large_string ('U') or numbers (boolean, integer, floating)")
    if Int(a[unsafe_offset=_ARRAY_N_BUFFERS]) != 2:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array with "
                    + String(Int(a[unsafe_offset=_ARRAY_N_BUFFERS])) + " buffers (2 expected)")
    var ab = arrow_buffers(a, what)
    validity = Int(ab[unsafe_offset=0])
    var indices = Int(ab[unsafe_offset=1])
    if indices == 0 and rows > 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary array without indices")
    var da = _I64P(unsafe_from_address=dict_array)
    # the dictionary's own two structs are exports too: a released one (release word 0) holds no buffers to read (was
    # not looked at: a released dictionary's buffers were read)
    if Int(ds[unsafe_offset=_SCHEMA_RELEASE]) == 0 or Int(da[unsafe_offset=_ARRAY_RELEASE]) == 0:
        raise Error("TypeError: mojolearn: " + what + "'s Arrow dictionary is already released")
    var dict_rows = Int(da[unsafe_offset=_ARRAY_LENGTH])
    var dict_offset = Int(da[unsafe_offset=_ARRAY_OFFSET])
    if dict_rows < 0 or dict_offset < 0:
        raise Error("TypeError: mojolearn: " + what + " is an Arrow dictionary of negative length or offset")
    arrow_span(dict_offset, dict_rows)  # lane w461: once per dictionary
    var dict_validity = 0
    var dict_offsets = 0
    var dict_data = 0
    _arrow_text_buffers(dict_array, what + " dictionary", dict_validity, dict_offsets, dict_data)
    # the k dictionary values keyed once (the old door's `_arrow_piece_keys`), then every index mapped
    var table = List[UInt64](length=max(dict_rows, 1), fill=UInt64(0))
    var tp = CategoryKeyPtr(unsafe_from_address=Int(table.unsafe_ptr()))
    category_keys_from_arrow_text(dict_validity, dict_offsets, dict_data, dict_wide, dict_offset, dict_rows, tp)
    category_keys_from_arrow_indices(validity, indices, index_size, signed, offset, n, tp, dict_rows, kp)
    _ = len(table)


def _fixed_text(name: String, piece: _I64P, n: Int, first: Int, feature: Int, dst: Int, stride: Int,
                keys: Int) raises -> _Fail:
    """A FIXED_TEXT piece (a numpy U or S column): its cells keyed as text into `keys` (the key a str or bytes cell
    of the same UTF-8 bytes gets) and parsed as numbers into `dst[r * stride]` (NaN where a cell is not one), with
    the first cell that is not a number kept for the numeric role (`category_fixed_text`, the old door's reader, run
    once per role over the column). UCS4 that is not Unicode is refused in either role, as the old door refused it."""
    var flags = Int(piece[unsafe_offset=3])
    var base = Int(piece[unsafe_offset=4])
    var itemsize = Int(piece[unsafe_offset=8])
    var row_stride = Int(piece[unsafe_offset=9])
    var wide = (flags & TABLE_FIXED_UCS4) != 0
    if (flags & TABLE_FIXED_SWAPPED) != 0:
        raise Error("TypeError: mojolearn: " + name + " is a unicode array in non-native byte order; pass it in "
                    + "native order (`X.astype(X.dtype.newbyteorder('='))`)")
    if itemsize < 0 or (wide and itemsize % 4 != 0) or (n > 0 and base == 0):
        raise Error("ValueError: mojolearn core: " + name + " column " + String(feature) + ": a fixed-width text piece of "
                    + String(itemsize) + "-byte cells at address " + String(base))
    if n <= 0:
        return _Fail(0, -1, 0, -1, False)
    # lane w461 (safe input): the last row's byte offset, and the n cells' bytes (which bound the reader's work count
    # and its scratch, a cell's bytes for each of at most n workers: category_fixed_text), cannot wrap; once per
    # piece, the rows then read freely
    _ = checked_mul(n, row_stride if row_stride >= 0 else -row_stride, "a fixed-width text column's row offsets")
    _ = checked_mul(n, itemsize, "a fixed-width text column's bytes")
    var key_slot = List[Int](length=1, fill=0)
    var number_slot = List[Int](length=1, fill=-1)
    var values = List[Float32](length=n, fill=_f32_nan())
    var vp = CategoryF32Ptr(unsafe_from_address=Int(values.unsafe_ptr()))
    var kp = CategoryKeyPtr(unsafe_from_address=keys)
    var keyed = category_fixed_text(base, itemsize, wide, row_stride, 0, n, 1, Int(key_slot.unsafe_ptr()), kp, vp)
    if keyed[2] == CATEGORY_TEXT_INVALID:
        raise Error(table_refusal(name, TABLE_WHY_KEY_TEXT, keyed[0] + first, TABLE_WHERE_CELL, feature))
    var parsed = category_fixed_text(base, itemsize, wide, row_stride, 0, n, 1, Int(number_slot.unsafe_ptr()), kp,
                                     vp)
    _scatter(Int(values.unsafe_ptr()), n, dst, stride)
    _ = len(key_slot)
    _ = len(number_slot)
    _ = len(values)
    if parsed[2] == CATEGORY_TEXT_NOT_A_NUMBER:
        return _Fail(TABLE_WHY_TEXT_NOT_NUMBER, parsed[0], 0, -1, False)
    return _Fail(0, -1, 0, -1, False)


def _piece_at(pieces: Int, p: Int) -> _I64P:
    return _I64P(unsafe_from_address=pieces + 8 * TABLE_COLUMN_WORDS * p)


def _codes_item(dtype: Int, flags: Int, mut form: Int) -> Int:
    """The bytes of one code of a Categorical whose codes are `dtype` (0: not an integer dtype) and, in `form`, how its
    codes count (CATEGORY_CODES_*, from the piece's `flags` and the dtype's sign). Once per CODES piece."""
    form = CATEGORY_CODES_ONE_BASED if flags != 0 else 0
    if dtype == MEMBER_I8:
        return 1
    if dtype == ADMIT_DTYPE_I16:
        return 2
    if dtype == MEMBER_I32:
        return 4
    if dtype == MEMBER_I64:
        return 8
    var bytes = 0
    if dtype == MEMBER_U8:
        bytes = 1
    elif dtype == ADMIT_DTYPE_U16:
        bytes = 2
    elif dtype == MEMBER_U32:
        bytes = 4
    elif dtype == ADMIT_DTYPE_U64:
        bytes = 8
    if bytes > 0:
        form |= CATEGORY_CODES_UNSIGNED
    return bytes


def _codes(name: String, piece: _I64P, n: Int, feature: Int, dst: Int, stride: Int, keys: Int) raises -> _Fail:
    """A CODES piece (a pandas Categorical): its k categories read once (keys, and numbers where they are numbers;
    the old door's Categorical branch of `_pandas_frame`), then every row's code mapped to its category's key and
    number (`category_keys_from_codes` / `category_values_from_codes`: -1 is the missing category, a code outside
    -1 .. k-1 refused there in its words), rows across the workers."""
    var what = name + " column " + String(feature)
    var desc = Int(piece[unsafe_offset=4])
    if desc == 0:
        raise Error("ValueError: mojolearn core: " + what + ": a codes piece needs its codes descriptor (data)")
    var cw = _I64P(unsafe_from_address=desc)
    var code_dtype = Int(cw[unsafe_offset=1])
    # lane forms-c: the piece's flags say how its codes count (TABLE_COLUMN_ONE_BASED: R's factor, Julia's
    # CategoricalArray refs; unsigned dtypes: Julia's UInt refs); 0 is pandas' (signed, from 0, -1 missing)
    var piece_flags = Int(piece[unsafe_offset=3])
    if (piece_flags & ~TABLE_COLUMN_ONE_BASED) != 0:
        raise Error("ValueError: mojolearn core: " + what + ": a codes piece's flags " + String(piece_flags)
                    + " are not MOJOLEARN_COLUMN_ONE_BASED")
    var form = 0
    var itemsize = _codes_item(code_dtype, piece_flags, form)
    if itemsize == 0 or Int(cw[unsafe_offset=2]) != 1 or (Int(cw[unsafe_offset=4]) & ADMIT_STRIDED_SWAP) != 0:
        raise Error("TypeError: mojolearn: " + what + " is a Categorical whose codes are not native integers")
    if Int(cw[unsafe_offset=6]) != n:
        raise Error("ValueError: mojolearn core: " + what + ": a Categorical of " + String(Int(cw[unsafe_offset=6]))
                    + " codes where its piece says " + String(n))
    var codes = Int(cw[unsafe_offset=0])
    var code_stride = Int(cw[unsafe_offset=14])
    # lane w461 (safe input): codes lent for n rows are not NULL, and the last row's byte offset cannot wrap (once
    # per piece; the rows then read freely)
    if codes == 0 and n > 0:
        raise Error("ValueError: mojolearn core: " + what + ": a Categorical of " + String(n) + " codes at NULL")
    _ = checked_mul(n, code_stride if code_stride >= 0 else -code_stride, "a Categorical's code offsets")
    var cat_pieces = Int(piece[unsafe_offset=5])
    var cat_count = Int(piece[unsafe_offset=10])
    if cat_count < 0 or (cat_count > 0 and cat_pieces == 0):
        raise Error("ValueError: mojolearn core: " + what + ": a Categorical's categories are " + String(cat_count)
                    + " pieces at address " + String(cat_pieces))
    var k = 0
    for c in range(cat_count):  # driver-loop: over the categories' pieces
        var rows = Int(_piece_at(cat_pieces, c)[unsafe_offset=2])
        if rows < 0:
            raise Error("ValueError: mojolearn core: " + what + ": a categories piece of " + String(rows) + " rows")
        k = checked_add(k, rows, "a Categorical's categories")  # lane w461: once per categories piece
    var cat_keys = List[UInt64](length=max(k, 1), fill=UInt64(0))
    var cat_values = List[Float32](length=max(k, 1), fill=_f32_nan())
    var ck = Int(cat_keys.unsafe_ptr())
    var cv = Int(cat_values.unsafe_ptr())
    var out = _Fail(0, -1, 0, -1, False)
    var at = 0
    for c in range(cat_count):  # driver-loop: over the categories' pieces (each piece's rows on every worker)
        var cp = _piece_at(cat_pieces, c)
        var kind = Int(cp[unsafe_offset=0])
        var rows = Int(cp[unsafe_offset=2])
        var key_at = ck + 8 * at
        var value_at = cv + 4 * at
        if kind == TABLE_COLUMN_NUMBERS:
            _numbers(name, Int(cp[unsafe_offset=4]), rows, feature, value_at, 1, key_at)
        elif kind == TABLE_COLUMN_CELLS:
            var got = _cells(Int(cp[unsafe_offset=4]), Int(cp[unsafe_offset=5]), Int(cp[unsafe_offset=6]), Int(cp[unsafe_offset=7]), rows, value_at, 1, key_at)
            if got.bad:
                raise Error("ValueError: mojolearn core: " + what + " categories: a cell's tag is not a "
                            + "MOJOLEARN_CELL_* word, its text offsets run backwards, or a buffer it needs is NULL")
            if out.num_why == 0 and got.num_why != 0:
                out.num_why = got.num_why
                out.num_row = got.num_row + at
            if out.key_why == 0 and got.key_why != 0:
                out.key_why = got.key_why
                out.key_row = got.key_row + at
        elif kind == TABLE_COLUMN_ARROW:
            var category_width = 0
            if _arrow_number_kind(Int(cp[unsafe_offset=5]), category_width) != 0:
                # categories that are Arrow numbers (a plain number array or a dictionary of numbers) are numbers, as
                # a NUMBERS piece of categories above; was refused by `_arrow` ("admitted as string ... "), whose
                # words for a dictionary now name numbers. One look at the schema per categories piece
                _arrow_numbers(name, Int(cp[unsafe_offset=4]), Int(cp[unsafe_offset=5]), rows, feature, value_at, 1, key_at)
            else:
                _arrow(name, Int(cp[unsafe_offset=4]), Int(cp[unsafe_offset=5]), rows, feature, key_at)
                if out.num_why == 0:
                    out.num_why = TABLE_WHY_CODES_ARROW
                    out.num_row = -1
        else:
            raise Error("TypeError: mojolearn: " + what + " is a Categorical whose categories are not numbers or "
                        + "text; categories are admitted as numbers or text")
        at += rows
    var column = List[Float32](length=max(n, 1), fill=Float32(0.0))
    category_keys_from_codes(codes, itemsize, code_stride, n, CategoryKeyPtr(unsafe_from_address=ck), k,
                             CategoryKeyPtr(unsafe_from_address=keys), form)
    category_values_from_codes(codes, itemsize, code_stride, n, CategoryF32Ptr(unsafe_from_address=cv), k,
                               CategoryF32Ptr(unsafe_from_address=Int(column.unsafe_ptr())), form)
    _scatter(Int(column.unsafe_ptr()), n, dst, stride)
    _ = len(cat_keys)
    _ = len(cat_values)
    _ = len(column)
    return out^


def table_admit(name: String, address: Int, mut held: List[UInt64], kinds: Bool = False) raises -> TableAdmitted:
    """THE TABLE X of a call (module note): the `mojolearn_table` at `address` admitted into `held` (sized here; the
    caller keeps it alive past every read of the answer's addresses). Each feature's pieces must cover the table's
    rows in order; a feature is KEYED when any of its pieces is not NUMBERS. The pieces run one after another, each
    over every worker. `name` is the argument in refusals ("X"; "eval_set X", the old fit door's name). `kinds`: the
    reader reads the columns' KINDS (MEMBER_X_KINDS), so an Arrow dictionary of numbers is keyed and marked
    categorical (TABLE_INFO_CATEGORICAL); for every other reader it is the number column it encodes, with no key."""
    if address == 0:
        raise Error("ValueError: mojolearn core: " + name + ": the table descriptor is NULL")
    var t = _I64P(unsafe_from_address=address)
    var rows = Int(t[unsafe_offset=0])
    var cols = Int(t[unsafe_offset=1])
    var n_pieces = Int(t[unsafe_offset=2])
    var pieces = Int(t[unsafe_offset=3])
    if rows < 0 or cols < 0 or n_pieces < 0 or (n_pieces > 0 and pieces == 0):
        raise Error("ValueError: mojolearn core: " + name + ": a table of " + String(rows) + " rows, " + String(cols)
                    + " columns and " + String(n_pieces) + " pieces at address " + String(pieces))
    if cols == 0:
        raise Error("ValueError: mojolearn: " + name + " has no features")
    if rows > 0 and cols > n_pieces:
        # lane w461 (safe input): every column of a table with rows needs a piece, so a width past the pieces given
        # cannot be covered; refused before the per-column lists below are sized from it (was an allocation of any
        # stated width). One compare per table
        raise Error("ValueError: mojolearn core: " + name + ": a table of " + String(rows) + " rows and " + String(cols)
                    + " columns given in " + String(n_pieces) + " pieces (every column needs one)")
    var covered = List[Int](length=cols, fill=0)
    var keyed_of = List[Int](length=cols, fill=-1)
    for p in range(n_pieces):  # driver-loop: over the table's pieces (their words only)
        var w = _piece_at(pieces, p)
        var kind = Int(w[unsafe_offset=0])
        var feature = Int(w[unsafe_offset=1])
        var piece_rows = Int(w[unsafe_offset=2])
        if kind < TABLE_COLUMN_NUMBERS or kind > TABLE_COLUMN_CODES:
            raise Error("ValueError: mojolearn core: " + name + ": piece " + String(p) + " is of kind " + String(kind)
                        + ", not a MOJOLEARN_COLUMN_* word")
        if feature < 0 or feature >= cols or piece_rows < 0:
            raise Error("ValueError: mojolearn core: " + name + ": piece " + String(p) + " fills column " + String(feature)
                        + " with " + String(piece_rows) + " rows of a table of " + String(cols) + " columns")
        # lane w461 (safe input): the pieces' rows of one column cannot wrap to the table's rows (huge pieces did, and
        # then wrote past the dense X); one add per piece, as before
        covered[feature] = checked_add(covered[feature], piece_rows, "a table column's piece rows")
        var number_width = 0
        if kind != TABLE_COLUMN_NUMBERS and not (kind == TABLE_COLUMN_ARROW
                                                 and _arrow_number_kind(Int(w[unsafe_offset=5]), number_width) != 0
                                                 and not (kinds and _arrow_is_dictionary(Int(w[unsafe_offset=5])))):
            # (audit doors-data K: a numeric Arrow piece is numbers, as a NUMBERS piece: its feature stays unkeyed.
            # audit w1070a: for a reader of column KINDS (`kinds`), not a DICTIONARY of numbers, which the table gives
            # as a categorical: its feature is keyed, as a pandas Categorical of numbers (a CODES piece) always was, so
            # its info row says so, TABLE_INFO_CATEGORICAL; its numbers and its keys are the decoded column's,
            # `_arrow_numbers`. Every other reader pays no key pass for it: lane w1085)
            keyed_of[feature] = 0
    var keyed = 0
    var first_keyed = -1
    for j in range(cols):  # driver-loop: over the table's columns
        if covered[j] != rows:
            raise Error("ValueError: mojolearn core: " + name + " column " + String(j) + ": its pieces hold "
                        + String(covered[j]) + " rows of a table of " + String(rows))
        if keyed_of[j] >= 0:
            keyed_of[j] = keyed
            if first_keyed < 0:
                first_keyed = j
            keyed += 1
    # one block: the dense float32 X (two values a word), the keys, the info rows; every dense cell is written by
    # its piece (the coverage check above), so no zero-fill pass
    # lane w461 (safe input): the block's three sizes and their bytes cannot wrap (once per table)
    var cells = checked_mul(rows, cols, "a table's rows x columns")
    var dense_words = checked_add(cells, 1, "a table's rows x columns") // 2
    var key_words = checked_mul(keyed, rows, "a table's keyed rows")
    var info_words = keyed * TABLE_INFO_WORDS  # (keyed <= n_pieces: pieces of 96 bytes the caller holds, no wrap)
    if keyed > 0:
        info_words += 1  # lane w938: the table's own address after the info rows (TABLE_INFO_WORDS)
    var block_words = checked_add(checked_add(dense_words, key_words, "a table's words"), info_words, "a table's words")
    _ = checked_mul(block_words, 8, "a table's bytes")
    held = List[UInt64](unsafe_uninit_length=max(block_words, 1))
    var dense = Int(held.unsafe_ptr())
    var keys = dense + 8 * dense_words
    var info = keys + 8 * key_words
    var ip = _I64P(unsafe_from_address=info)
    if keyed > 0:
        ip[unsafe_offset=keyed * TABLE_INFO_WORDS] = Int64(address)
    for j in range(cols):  # driver-loop: over the table's columns (the keyed ones' info rows)
        var k = keyed_of[j]
        if k >= 0:
            ip[unsafe_offset=k * TABLE_INFO_WORDS] = Int64(j)
            for word in range(1, TABLE_INFO_WORDS):  # small-loop(the info words)
                ip[unsafe_offset=k * TABLE_INFO_WORDS + word] = Int64(-1 if (word == 2 or word == 5) else 0)
            ip[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_GIVEN] = Int64(j)
    var start = List[Int](length=cols, fill=0)
    for p in range(n_pieces):  # driver-loop: over the table's pieces (each piece's rows run on every worker)
        var w = _piece_at(pieces, p)
        var kind = Int(w[unsafe_offset=0])
        var feature = Int(w[unsafe_offset=1])
        var n = Int(w[unsafe_offset=2])
        var s = start[feature]
        start[feature] = s + n
        var dst = dense + 4 * (s * cols + feature)
        var k = keyed_of[feature]
        var kdst = keys + 8 * (k * rows + s) if k >= 0 else 0
        var got = _Fail(0, -1, 0, -1, False)
        if kind == TABLE_COLUMN_NUMBERS:
            _numbers(name, Int(w[unsafe_offset=4]), n, feature, dst, cols, kdst)
        elif kind == TABLE_COLUMN_CELLS:
            got = _cells(Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]), Int(w[unsafe_offset=6]), Int(w[unsafe_offset=7]), n, dst, cols, kdst)
            if got.bad:
                raise Error("ValueError: mojolearn core: " + name + " column " + String(feature) + ": a cell's tag "
                            + "is not a MOJOLEARN_CELL_* word, its text offsets run backwards, or a buffer it "
                            + "needs is NULL")
            if got.num_why == TABLE_WHY_OVERFLOW and got.key_why == TABLE_WHY_OVERFLOW:
                # an integer outside int64 is refused in either role (the old door's PyLong read), where it is
                raise Error(table_refusal(name, TABLE_WHY_OVERFLOW, got.num_row + s, TABLE_WHERE_CELL, feature))
        elif kind == TABLE_COLUMN_FIXED_TEXT:
            got = _fixed_text(name, w, n, s, feature, dst, cols, kdst)
            if n > 0:  # (its feature is keyed: it is no NUMBERS piece)
                ip[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_FIXED] = Int64(1)
        elif kind == TABLE_COLUMN_ARROW:
            var arrow_width = 0
            if _arrow_number_kind(Int(w[unsafe_offset=5]), arrow_width) != 0:
                # audit doors-data K (ADDITIONS): an Arrow-backed number column read as numbers (the old door's read)
                _arrow_numbers(name, Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]), n, feature, dst, cols, kdst)
                # (audit w1070a) a dictionary of numbers is a categorical column too, whatever its categories are
                # (scikit-learn's 'from_dtype' reads the dtype, not the categories' kind); its feature is keyed (above)
                if n > 0 and k >= 0 and _arrow_is_dictionary(Int(w[unsafe_offset=5])):
                    ip[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_CATEGORICAL] = Int64(1)
            else:
                _arrow(name, Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]), n, feature, kdst)
                _fill_nan(n, dst, cols)
                got.num_why = TABLE_WHY_ARROW_OUTSIDE
                # (audit w1070a) a dictionary of text is a categorical column (TABLE_INFO_CATEGORICAL); `_arrow` has
                # proved the schema. One word read a piece
                if n > 0 and _arrow_is_dictionary(Int(w[unsafe_offset=5])):
                    ip[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_CATEGORICAL] = Int64(1)
        else:
            got = _codes(name, w, n, feature, dst, cols, kdst)
            if n > 0:  # (audit w1070a) a CODES piece is a categorical column; its feature is keyed (no NUMBERS piece)
                ip[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_CATEGORICAL] = Int64(1)
            if got.num_why == TABLE_WHY_OVERFLOW or got.key_why == TABLE_WHY_OVERFLOW:
                var row = got.num_row if got.num_why == TABLE_WHY_OVERFLOW else got.key_row
                raise Error(table_refusal(name, TABLE_WHY_OVERFLOW, row, TABLE_WHERE_CATEGORIES, feature))
        # the first refusal of each role, in row order (the pieces of a feature come in row order); a categories
        # row stays a categories row
        var place = TABLE_WHERE_CATEGORIES if kind == TABLE_COLUMN_CODES else TABLE_WHERE_CELL
        var shift = 0 if kind == TABLE_COLUMN_CODES else s
        if k >= 0 and got.num_why != 0 and ip[unsafe_offset=k * TABLE_INFO_WORDS + 1] == 0:
            ip[unsafe_offset=k * TABLE_INFO_WORDS + 1] = Int64(got.num_why)
            ip[unsafe_offset=k * TABLE_INFO_WORDS + 2] = Int64(got.num_row + shift if got.num_row >= 0 else -1)
            ip[unsafe_offset=k * TABLE_INFO_WORDS + 3] = Int64(place)
        if k >= 0 and got.key_why != 0 and ip[unsafe_offset=k * TABLE_INFO_WORDS + 4] == 0:
            ip[unsafe_offset=k * TABLE_INFO_WORDS + 4] = Int64(got.key_why)
            ip[unsafe_offset=k * TABLE_INFO_WORDS + 5] = Int64(got.key_row + shift if got.key_row >= 0 else -1)
            ip[unsafe_offset=k * TABLE_INFO_WORDS + 6] = Int64(place)
    _ = len(covered)
    _ = len(keyed_of)
    _ = len(start)
    return TableAdmitted(dense, keys, info, rows, cols, keyed, first_keyed)


def table_call_in(mut call: MemberCall, family: Int, mut held: List[UInt64], kind: Int = -1, mask: Int = 0) raises:
    """THE TABLE X of a call, ONE body for every caller (lane forms-c: the C boundary, capi/mojolearn_core_capi.mojo
    `_strided_in`, and the Mojo API's in-process Member, mojo_api/member.mojo, called it each with its own copy): an X
    whose dtype carries TABLE_X admitted once by `table_admit` into `held` (the dense float32 X, the keyed columns'
    keys and info rows, kept alive by the caller past the member call), `call.x` the dense X and `call.x_text` /
    `x_text_info` the keys used by GradientBoosting, imported CatBoost ensembles and (lanes w938, w938a) the members of
    MEMBER_X_TEXTS (`mask`, the state's capabilities), for which they are given only when a column may hold texts. Other
    models require numerical columns. The caller has tested the bit (one test for every other call). Whether the state
    reads the columns' kinds (MEMBER_X_KINDS) is one more bit of `mask`, read once per table X."""
    var descriptor = call.x.data
    var listed = List[Int64]()
    var strided = arrow_fixed_list_strided("X", descriptor, listed)
    if not strided and arrow_column_strided(descriptor, listed):
        # audit interchange (no refusal on a path that served): one column goes by the strided admission only in a
        # dtype it takes BY POINTER (float32, int32, int64: the zero-copy this route is for, the member's cast the
        # strided X's). A float64 or uint64 column stays on `table_admit` (one copy, as before): through the strided
        # route a float64 value beyond float32's range and a uint64 above 2^63 were REFUSED, where the table served
        # them (float32 infinity; the value rounded). (A fixed-size list was refused before: it takes the strided rule.)
        var d = Int(listed[1])
        strided = d == MEMBER_F32 or d == MEMBER_I32 or d == MEMBER_I64
    if strided:
        # lane interchange (DLPack and Arrow at the C boundary): an X that is ONE Arrow fixed-size list of numbers (a
        # matrix in one buffer) or ONE null-free Arrow number column is the strided matrix it is, admitted by the one
        # strided admission as a strided X is (capi `_strided_in`: core reals by pointer, any other dtype converted once
        # straight to float32): no table pass, no copy of a float32 / float64 / int32 / int64 matrix, and the same
        # words as the same values given as a strided array. Once per table X; any other table keeps `table_admit`
        var a = admission_array(Int(listed.unsafe_ptr()), ADMIT_ACCEPT_CORE_REALS, ADMIT_RANK_2, "X", False, True, held)
        _ = len(listed)
        call.x = MemberMatrix(a.address, a.rows, a.cols, a.dtype)
        return
    if ((mask & MEMBER_X_DOCUMENTS) == 0 and Int(_I64P(unsafe_from_address=descriptor)[unsafe_offset=4]) == TABLE_LIST):
        raise Error(admission_rank_text("X", 1, ADMIT_RANK_2))  # (a list of texts to an estimator that reads a matrix)
    var t = table_admit("X", descriptor, held, (mask & MEMBER_X_KINDS) != 0)
    # ImportedTreeModel (EXPLAIN kind 3: xtrees/import_member.mojo IMPORT_KIND, not imported into this shared module)
    # resolves its model format at load.
    # Its predict entry checks the column roles against the loaded model.
    var takes_keys = t.keyed > 0 and (family == MEMBER_FAMILY_GBDT or (family == MEMBER_FAMILY_EXPLAIN and kind == 3))
    if t.keyed > 0 and not takes_keys:
        # lane caps-behind-c (the old preprocessing doors' categorical and nullable exports, e8b04101e1^
        # bindings/prep_category_pyapi_unpack.mojo / prep_transform_pyapi_unpack.mojo, x_prep/prep_boundary_impl.mojo):
        # a keyed column whose every value is a number (a Categorical of numbers, object cells of numbers and
        # pandas.NA, fixed-width text that spells numbers) is read as its numbers by every family, as the old doors
        # exported it; the first column that holds something that is not a number (text, None, Arrow text, a
        # Categorical of text) is refused as before (`table_family_refusal`). One pass over the keyed columns' info
        # rows, once per table X.
        # Lanes w938, w938a: a member of MEMBER_X_TEXTS is handed the keys when a column may hold texts, and none when
        # every column is numbers: whether this X holds texts is decided here, once, and nowhere after.
        var info = MemberMatrix(t.info, t.keyed, TABLE_INFO_WORDS, MEMBER_I64)
        if (mask & MEMBER_X_TEXTS) != 0:
            takes_keys = _may_hold_texts(info)
        else:
            table_numbers(info)
    if (mask & MEMBER_X_DOCUMENTS) != 0 and t.rows > 0:
        # A LIST OF DOCUMENTS (audit w1095a): the state reads texts and nothing else (a Pipeline whose first step is a text
        # vectorizer, a search over such, a vectorizer): X is the documents where the caller has them. One bit test for
        # every other table X
        var docs = DocumentRows()
        table_documents(MemberMatrix(t.dense, t.rows, t.cols, MEMBER_F32),
                        MemberMatrix(t.keys, t.keyed, t.rows, MEMBER_I64) if t.keyed > 0 else MemberMatrix(),
                        MemberMatrix(t.info, t.keyed, TABLE_INFO_WORDS, MEMBER_I64), docs)
        call.x = member_documents_view(_documents_held(docs, held), t.rows)
        return
    # an empty table keeps a non-NULL X of 0 rows and its width (`_x_view`'s rule: refused with its shape)
    call.x = MemberMatrix(t.dense if t.rows > 0 else descriptor, t.rows, t.cols, MEMBER_F32)
    if takes_keys and t.rows > 0:
        call.x_text = MemberMatrix(t.keys, t.keyed, t.rows, MEMBER_I64)
        call.x_text_info = MemberMatrix(t.info, t.keyed, TABLE_INFO_WORDS, MEMBER_I64)


def _may_hold_texts(info: MemberMatrix) -> Bool:
    """Whether a keyed column may hold a text: a cell of it is no number, or a piece of it is fixed-width text. One pass
    over the info rows."""
    var ip = _I64P(unsafe_from_address=info.data)
    for k in range(info.rows):  # small-loop(the keyed columns' info rows)
        if (Int(ip[unsafe_offset=k * TABLE_INFO_WORDS + 1]) != TABLE_WHY_NONE
                or Int(ip[unsafe_offset=k * TABLE_INFO_WORDS + TABLE_INFO_FIXED]) != 0):
            return True
    return False


def table_numbers(info: MemberMatrix) raises:
    """The columns of a table X given to an estimator, or to a step of a Pipeline, a FeatureUnion or a ColumnTransformer,
    that reads numbers: the first one with a cell that is no number is refused in `table_family_refusal`'s words. One
    pass over the info rows, once per table X (and per step it goes to)."""
    var ip = _I64P(unsafe_from_address=info.data)
    for k in range(info.rows):  # small-loop(the keyed columns' info rows)
        if Int(ip[unsafe_offset=k * TABLE_INFO_WORDS + 1]) != TABLE_WHY_NONE:
            raise Error(table_family_refusal(Int(ip[unsafe_offset=k * TABLE_INFO_WORDS])))


struct TableColumns(Copyable, Movable):
    """The keys and info rows of some columns of a table X (`table_select`), as `MemberCall.x_text` / `x_text_info` hold a
    whole table's: a FeatureUnion's or a ColumnTransformer's entry is lent its own columns' (lane w938a). Empty when
    those columns are numbers. The caller keeps it past the calls it is lent to."""
    var keys: List[UInt64]
    var info: List[Int64]
    var keyed: Int
    var rows: Int

    def __init__(out self):
        self.keys = List[UInt64]()
        self.info = List[Int64]()
        self.keyed = 0
        self.rows = 0

    def lend(self, mut call: MemberCall):
        """These columns' keys as the call's; none when they are numbers."""
        if self.keyed > 0:
            call.x_text = MemberMatrix(Int(self.keys.unsafe_ptr()), self.keyed, self.rows, MEMBER_I64)
            call.x_text_info = MemberMatrix(Int(self.info.unsafe_ptr()), self.keyed, TABLE_INFO_WORDS, MEMBER_I64)


def table_columns_numbers(info: MemberMatrix, columns: List[Int32]) raises:
    """`table_numbers` of the columns `columns` alone: those one entry of a FeatureUnion or a ColumnTransformer that reads
    numbers selects. Once per such entry and call of a table with texts."""
    var ip = _I64P(unsafe_from_address=info.data)
    for i in range(len(columns)):  # driver-loop: over the entry's columns (their info rows)
        for k in range(info.rows):  # small-loop(the keyed columns)
            if (Int(ip[unsafe_offset=k * TABLE_INFO_WORDS]) == Int(columns[i])
                    and Int(ip[unsafe_offset=k * TABLE_INFO_WORDS + 1]) != TABLE_WHY_NONE):
                raise Error(table_family_refusal(Int(columns[i])))


def table_select(text: MemberMatrix, info: MemberMatrix, columns: List[Int32]) -> TableColumns:
    """The columns `columns` of a table X (its call's `x_text`, `x_text_info`) for one entry of a FeatureUnion or a
    ColumnTransformer that takes columns of texts (MEMBER_X_TEXTS): new column i is column `columns[i]`, whatever their
    order and however often one is named; empty when none of them may hold a text. Once per entry and call of a table
    with texts: each selected keyed column's keys are copied once, the columns across the workers."""
    var ip = _I64P(unsafe_from_address=info.data)
    var chosen = TableColumns()
    var from_row = List[Int]()  # the key row of each selected keyed column
    var may = False
    for i in range(len(columns)):  # driver-loop: over the entry's columns (their info rows)
        for k in range(info.rows):  # small-loop(the keyed columns)
            var row = k * TABLE_INFO_WORDS
            if Int(ip[unsafe_offset=row]) != Int(columns[i]):
                continue
            may = may or Int(ip[unsafe_offset=row + 1]) != TABLE_WHY_NONE or Int(ip[unsafe_offset=row + TABLE_INFO_FIXED]) != 0
            from_row.append(k)
            chosen.info.append(Int64(i))
            for word in range(1, TABLE_INFO_WORDS):  # small-loop(the info words)
                chosen.info.append(ip[unsafe_offset=row + word])
            break
    if not may:
        return TableColumns()
    chosen.info.append(ip[unsafe_offset=info.rows * TABLE_INFO_WORDS])  # the caller's table (`table_column_texts`)
    var n = text.cols
    chosen.keyed = len(from_row)
    chosen.rows = n
    chosen.keys = List[UInt64](unsafe_uninit_length=chosen.keyed * n)  # every key is written below
    var src = CategoryKeyPtr(unsafe_from_address=text.data)
    var dst = CategoryKeyPtr(unsafe_from_address=Int(chosen.keys.unsafe_ptr()))

    def copy_column(q: Int) {imm src, imm dst, imm from_row, imm n}:
        unsafe_memcpy(dest=dst.unsafe_offset(q * n), src=src.unsafe_offset(from_row[q] * n), count=n)

    host_parallelize(copy_column, chosen.keyed, chosen.keyed * n)  # one word moved a key
    return chosen^


@fieldwise_init
struct _TextPiece(Copyable, Movable):
    """Where the texts of one piece of a column are, resolved once per piece (lane w938); its rows are rows `first` ..
    `first + rows` of the column (of the categories, for a Categorical's own pieces)."""
    var kind: Int      # TABLE_COLUMN_*; TABLE_COLUMN_NUMBERS: a piece that holds no text
    var first: Int
    var rows: Int
    var data: Int      # CELLS, ARROW: the UTF-8 bytes; FIXED_TEXT: row 0's cell; CODES: the codes
    var offsets: Int   # CELLS (int64), ARROW: where each text starts in `data`
    var wide: Bool     # ARROW: int64 offsets; FIXED_TEXT: UCS4 cells
    var at: Int        # ARROW: the slot of the first text
    var indices: Int   # ARROW: a dictionary's indices (0: a plain array)
    var index_at: Int  # ARROW: the slot of the first index
    var signed: Bool   # ARROW: signed indices
    var item: Int      # FIXED_TEXT: a cell's bytes; CODES: a code's; ARROW: an index's
    var stride: Int    # FIXED_TEXT, CODES: the bytes from one row to the next
    var form: Int      # CODES: CATEGORY_CODES_*
    var cats: Int      # CODES: the first of its categories' pieces
    var cat_count: Int


def _text_piece(what: String, w: _I64P, first: Int) raises -> _TextPiece:
    """The `_TextPiece` of a CELLS, FIXED_TEXT or ARROW piece `table_admit` has already read and checked (a NUMBERS
    piece, or an Arrow column of numbers, holds no text). A CODES piece is its caller's."""
    var kind = Int(w[unsafe_offset=0])
    var piece = _TextPiece(TABLE_COLUMN_NUMBERS, first, Int(w[unsafe_offset=2]), 0, 0, False, 0, 0, 0, False, 0, 0, 0, 0, 0)
    if piece.rows <= 0:
        return piece^
    if kind == TABLE_COLUMN_CELLS:
        piece.kind = kind
        piece.data = Int(w[unsafe_offset=6])
        piece.offsets = Int(w[unsafe_offset=7])
    elif kind == TABLE_COLUMN_FIXED_TEXT:
        piece.kind = kind
        piece.data = Int(w[unsafe_offset=4])
        piece.wide = (Int(w[unsafe_offset=3]) & TABLE_FIXED_UCS4) != 0
        piece.item = Int(w[unsafe_offset=8])
        piece.stride = Int(w[unsafe_offset=9])
    elif kind == TABLE_COLUMN_ARROW:
        var width = 0
        if _arrow_number_kind(Int(w[unsafe_offset=5]), width) != 0:
            return piece^
        piece.kind = kind
        var a = _I64P(unsafe_from_address=Int(w[unsafe_offset=4]))
        var s = _I64P(unsafe_from_address=Int(w[unsafe_offset=5]))
        var validity = 0
        if Int(s[unsafe_offset=_SCHEMA_DICTIONARY]) == 0:
            _ = _format_text_kind(Int(s[unsafe_offset=_SCHEMA_FORMAT]), piece.wide)
            _arrow_text_buffers(Int(w[unsafe_offset=4]), what, validity, piece.offsets, piece.data)
            piece.at = Int(a[unsafe_offset=_ARRAY_OFFSET])
        else:
            piece.item = _format_index(Int(s[unsafe_offset=_SCHEMA_FORMAT]), piece.signed)
            piece.indices = Int(arrow_buffers(a, what)[unsafe_offset=1])
            piece.index_at = Int(a[unsafe_offset=_ARRAY_OFFSET])
            var ds = _I64P(unsafe_from_address=Int(s[unsafe_offset=_SCHEMA_DICTIONARY]))
            var dict_array = Int(a[unsafe_offset=_ARRAY_DICTIONARY])
            _ = _format_text_kind(Int(ds[unsafe_offset=_SCHEMA_FORMAT]), piece.wide)
            _arrow_text_buffers(dict_array, what + " dictionary", validity, piece.offsets, piece.data)
            piece.at = Int(_I64P(unsafe_from_address=dict_array)[unsafe_offset=_ARRAY_OFFSET])
    return piece^


def _piece_of(pieces: List[_TextPiece], begin: Int, count: Int, row: Int) -> Int:
    """The piece among pieces[begin .. begin + count) that holds `row` (they are in row order and cover it)."""
    var lo = begin
    var hi = begin + count
    while hi - lo > 1:  # small-loop(the pieces of one column, halved)
        var mid = (lo + hi) // 2
        if pieces[mid].first <= row:
            lo = mid
        else:
            hi = mid
    return lo


def _piece_text(p: _TextPiece, row: Int, mut text: List[UInt8]) -> Bool:
    """The text of row `row` of a CELLS, FIXED_TEXT or ARROW piece appended to `text` with a NUL after it; False when it
    holds a NUL itself (no form of a text here can)."""
    var src = p.data
    var nbytes = 0
    var scratch = List[UInt8]()
    if p.kind == TABLE_COLUMN_FIXED_TEXT:
        src += row * p.stride
        if p.wide:
            var cells = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)
            var chars = p.item // 4
            while chars > 0 and cells[unsafe_offset=chars - 1] == 0:  # small-loop(NumPy's trailing padding)
                chars -= 1
            scratch = List[UInt8](length=max(p.item, 1), fill=UInt8(0))
            var ok = True
            nbytes = _ucs4_to_utf8(src, chars, _U8P(unsafe_from_address=Int(scratch.unsafe_ptr())), ok)
            src = Int(scratch.unsafe_ptr())
        else:
            var cell = _U8P(unsafe_from_address=src)
            nbytes = p.item
            while nbytes > 0 and cell[unsafe_offset=nbytes - 1] == 0:  # small-loop(NumPy's trailing padding)
                nbytes -= 1
    else:
        var slot = row
        if p.kind == TABLE_COLUMN_ARROW:
            if p.indices != 0:
                slot = _arrow_index_at(p.indices, p.item, p.signed, p.index_at + row)
            slot += p.at
        var lo: Int
        if p.kind == TABLE_COLUMN_CELLS or p.wide:
            var at = _I64P(unsafe_from_address=p.offsets)
            lo = Int(at[unsafe_offset=slot])
            nbytes = Int(at[unsafe_offset=slot + 1]) - lo
        else:
            var at = _I32P(unsafe_from_address=p.offsets)
            lo = Int(at[unsafe_offset=slot])
            nbytes = Int(at[unsafe_offset=slot + 1]) - lo
        src += lo
    var whole = True
    var bytes = _U8P(unsafe_from_address=src)
    for b in range(nbytes):  # small-loop(the bytes of one text)
        whole = whole and bytes[unsafe_offset=b] != 0
        text.append(bytes[unsafe_offset=b])
    text.append(UInt8(0))
    _ = len(scratch)  # read through `src` above
    return whole


def table_column_texts(info: MemberMatrix, feature: Int, rows: List[Int]) raises -> List[UInt8]:
    """THE TEXTS OF SOME CELLS of a table X (lane w938): the cells `rows` of column `feature`, each of which `table_admit`
    keyed as a text, as UTF-8 values with a NUL after each, in the order of `rows`. An encoder's fit asks for one row of
    each distinct key, so the texts it keeps are read once and no other cell's. `info` is the call's `x_text_info`, whose
    last word is the caller's table, and `feature` the column AS GIVEN (the info row's TABLE_INFO_GIVEN word: a call's
    columns may be a selection of the table's, or in another order). The texts are read across the workers. Every address
    read here is one `table_admit` checked for this call: the pieces cover the table's rows (so a row lies in its piece),
    a piece's buffers are given, a text's offsets do not run backwards, a code names a category and an index a dictionary
    value; the caller lends the table for the whole call."""
    var column = List[_TextPiece]()
    var cats = List[_TextPiece]()
    _column_pieces(info, feature, column, cats)
    var k = len(rows)
    if k == 0 or len(column) == 0:
        return List[UInt8]()
    var units = max(1, host_predict_task_count_work(k, k * 64))
    var chunk = host_predict_chunk(k, units)
    var parts = List[List[UInt8]](length=units, fill=List[UInt8]())
    var broken = List[Int](length=units, fill=-1)

    # Task u writes slot u of `parts` and `broken` alone, so the answer does not depend on the split.
    def read_task(u: Int) {mut parts, mut broken, imm column, imm cats, imm rows, imm chunk, imm k}:
        var own = List[UInt8]()
        for i in range(u * chunk, min((u + 1) * chunk, k)):  # small-loop(this task's distinct texts)
            var at = _piece_of(column, 0, len(column), rows[i])
            var row = rows[i] - column[at].first
            var whole: Bool
            if column[at].kind == TABLE_COLUMN_CODES:
                var code = category_code_form_at(column[at].data, column[at].item, column[at].stride, row,
                                                 column[at].form)
                var c = _piece_of(cats, column[at].cats, column[at].cat_count, code)
                whole = _piece_text(cats[c], code - cats[c].first, own)
            else:
                whole = _piece_text(column[at], row, own)
            if not whole and broken[u] < 0:
                broken[u] = rows[i]
        parts[u] = own^

    host_parallelize(read_task, units)
    var texts = List[UInt8]()
    for u in range(units):  # driver-loop: over the tasks, in order
        if broken[u] >= 0:
            raise Error("ValueError: mojolearn: " + _cell("X", broken[u], feature) + " is a text with a NUL character in "
                        + "it, which a category cannot hold")
        texts.extend(parts[u].copy())
    return texts^


def _column_pieces(info: MemberMatrix, feature: Int, mut column: List[_TextPiece], mut cats: List[_TextPiece]) raises:
    """The pieces of column `feature` of the caller's table (the last word of `info`), in row order, and those of its
    categories. ONE BODY (audit w1095a: moved out of `table_column_texts` for `table_documents`)."""
    var table = Int(_I64P(unsafe_from_address=info.data)[unsafe_offset=info.rows * TABLE_INFO_WORDS])
    var t = _I64P(unsafe_from_address=table)
    var n_pieces = Int(t[unsafe_offset=2])
    var what = String("X column ") + String(feature)
    var first = 0
    for q in range(n_pieces):  # driver-loop: over the table's pieces (their words only)
        var w = _piece_at(Int(t[unsafe_offset=3]), q)
        if Int(w[unsafe_offset=1]) != feature or Int(w[unsafe_offset=2]) <= 0:
            continue
        if Int(w[unsafe_offset=0]) == TABLE_COLUMN_CODES:
            var cw = _I64P(unsafe_from_address=Int(w[unsafe_offset=4]))
            var piece = _TextPiece(TABLE_COLUMN_CODES, first, Int(w[unsafe_offset=2]), Int(cw[unsafe_offset=0]), 0, False, 0, 0, 0, False, 0,
                                   Int(cw[unsafe_offset=14]), 0, len(cats), 0)
            piece.item = _codes_item(Int(cw[unsafe_offset=1]), Int(w[unsafe_offset=3]), piece.form)
            var category = 0
            for c in range(Int(w[unsafe_offset=10])):  # driver-loop: over the categories' pieces
                var cp = _piece_at(Int(w[unsafe_offset=5]), c)
                if Int(cp[unsafe_offset=2]) > 0:
                    cats.append(_text_piece(what, cp, category))
                    category += Int(cp[unsafe_offset=2])
            piece.cat_count = len(cats) - piece.cats
            column.append(piece^)
        else:
            column.append(_text_piece(what, w, first))
        first += Int(w[unsafe_offset=2])


def _piece_span(p: _TextPiece, row: Int, mut nbytes: Int) -> Int:
    """The address of the UTF-8 bytes of row `row` of a CELLS or ARROW piece, or of a FIXED_TEXT one's cell, and their
    count (a fixed-width cell's without NumPy's trailing padding; of UCS4 cells, still UCS4)."""
    if p.kind == TABLE_COLUMN_FIXED_TEXT:
        var src = p.data + row * p.stride
        if p.wide:
            var cells = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=src)
            var chars = p.item // 4
            while chars > 0 and cells[unsafe_offset=chars - 1] == 0:  # small-loop(NumPy's trailing padding)
                chars -= 1
            nbytes = 4 * chars
        else:
            var cell = _U8P(unsafe_from_address=src)
            nbytes = p.item
            while nbytes > 0 and cell[unsafe_offset=nbytes - 1] == 0:  # small-loop(NumPy's trailing padding)
                nbytes -= 1
        return src
    var slot = row
    if p.kind == TABLE_COLUMN_ARROW:
        if p.indices != 0:
            slot = _arrow_index_at(p.indices, p.item, p.signed, p.index_at + row)
        slot += p.at
    var lo: Int
    if p.kind == TABLE_COLUMN_CELLS or p.wide:
        var at = _I64P(unsafe_from_address=p.offsets)
        lo = Int(at[unsafe_offset=slot])
        nbytes = Int(at[unsafe_offset=slot + 1]) - lo
    else:
        var at = _I32P(unsafe_from_address=p.offsets)
        lo = Int(at[unsafe_offset=slot])
        nbytes = Int(at[unsafe_offset=slot + 1]) - lo
    return p.data + lo


def table_documents(x: MemberMatrix, text: MemberMatrix, info: MemberMatrix, mut docs: DocumentRows) raises:
    """A TABLE X THAT IS A LIST OF DOCUMENTS (audit w1095a): its one column's texts (`text`, `info`: its keys and info row, a
    call's `x_text` and `x_text_info`), as the addresses and byte counts a text vectorizer reads (core/member_csr_x.mojo
    DocumentRows; `docs.laid()` then answers their block). A text is read where the caller has it; only UCS4 cells (NumPy's
    fixed-width str) are written as UTF-8 into `docs.owned`. A row that is no text is refused, the first one in row order.
    Once a call, one pass over the rows on the host's cores; the addresses are those `table_admit` checked for this call."""
    if x.cols != 1:
        raise Error("ValueError: mojolearn: documents are one text a row, and X has " + String(x.cols) + " columns: select the "
                    + "column of texts (a ColumnTransformer gives one step one column)")
    if not text.given() or text.rows != 1 or text.cols != x.rows:
        raise Error("TypeError: mojolearn: X holds numbers where a text vectorizer reads documents (str or bytes)")
    var n = x.rows
    var column = List[_TextPiece]()
    var cats = List[_TextPiece]()
    var given = Int(_I64P(unsafe_from_address=info.data)[unsafe_offset=TABLE_INFO_GIVEN])
    _column_pieces(info, given, column, cats)
    docs.starts = List[Int](length=n, fill=0)
    docs.sizes = List[Int](length=n, fill=0)
    docs.owned = List[UInt8]()
    var keys = text.data
    var starts_at = Int(docs.starts.unsafe_ptr())
    var sizes_at = Int(docs.sizes.unsafe_ptr())
    var units = max(1, host_predict_task_count_work(n, n * 16))
    var chunk = host_predict_chunk(n, units)
    var refused = List[Int](length=units, fill=-1)
    var turned = List[Int](length=units, fill=0)  # the most bytes each task's UCS4 cells take as UTF-8 (4 a character)

    def place(u: Int) {mut refused, mut turned, imm column, imm cats, imm chunk, imm n, imm keys, imm starts_at, imm sizes_at}:
        var kp = CategoryKeyPtr(unsafe_from_address=keys)
        var starts = _IntP(unsafe_from_address=starts_at)
        var sizes = _IntP(unsafe_from_address=sizes_at)
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native input marshaling: one host task's rows
            var at = _piece_of(column, 0, len(column), r)
            var row = r - column[at].first
            var fixed = column[at].kind == TABLE_COLUMN_FIXED_TEXT
            if not fixed and (kp[unsafe_offset=r] & CATEGORY_TAG_TEXT) == 0:
                refused[u] = r
                return
            var nbytes = 0
            if column[at].kind == TABLE_COLUMN_CODES:
                var code = category_code_form_at(column[at].data, column[at].item, column[at].stride, row, column[at].form)
                var c = _piece_of(cats, column[at].cats, column[at].cat_count, code)
                starts[unsafe_offset=r] = _piece_span(cats[c], code - cats[c].first, nbytes)
                fixed = cats[c].kind == TABLE_COLUMN_FIXED_TEXT
                if fixed and cats[c].wide:
                    turned[u] += nbytes
                    nbytes = -nbytes
            else:
                starts[unsafe_offset=r] = _piece_span(column[at], row, nbytes)
                if fixed and column[at].wide:
                    turned[u] += nbytes
                    nbytes = -nbytes  # (UCS4 still: written as UTF-8 below)
            sizes[unsafe_offset=r] = nbytes

    host_parallelize(place, units)
    var wide = 0
    for u in range(units):  # driver-loop: over the tasks, in row order
        if refused[u] >= 0:
            var r = refused[u]
            if CategoryKeyPtr(unsafe_from_address=keys)[unsafe_offset=r] == CATEGORY_KEY_MISSING:
                raise Error("ValueError: mojolearn: np.nan is an invalid document, expected byte or unicode string. (document "
                            + String(r) + ")")
            raise Error("TypeError: mojolearn: document " + String(r) + " is no text: a text vectorizer reads str or bytes")
        var most = turned[u]
        turned[u] = wide  # (where this task's texts go)
        wide += most
    if wide == 0:
        return
    docs.owned = List[UInt8](length=wide, fill=UInt8(0))
    var owned_at = Int(docs.owned.unsafe_ptr())
    var spoiled = List[Int](length=units, fill=-1)

    def turn(u: Int) {mut spoiled, imm turned, imm chunk, imm n, imm owned_at, imm starts_at, imm sizes_at}:
        var starts = _IntP(unsafe_from_address=starts_at)
        var sizes = _IntP(unsafe_from_address=sizes_at)
        var at = owned_at + turned[u]
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native input marshaling: one host task's rows
            if sizes[unsafe_offset=r] < 0:
                var ok = True
                var wrote = _ucs4_to_utf8(starts[unsafe_offset=r], -sizes[unsafe_offset=r] // 4, _U8P(unsafe_from_address=at), ok)
                if not ok and spoiled[u] < 0:
                    spoiled[u] = r
                starts[unsafe_offset=r] = at
                sizes[unsafe_offset=r] = wrote
                at += wrote

    host_parallelize(turn, units)
    for u in range(units):  # driver-loop: over the tasks, in row order
        if spoiled[u] >= 0:
            raise Error("ValueError: mojolearn: document " + String(spoiled[u]) + " is not valid text (it cannot be encoded as "
                        + "UTF-8)")


def _documents_held(mut docs: DocumentRows, mut held: List[UInt64]) -> Int:
    """The block of `docs` (core/member_csr_x.mojo FORM_DOCUMENTS) moved into the caller's words `held`, which outlive the
    call: its address. Two words a document, and the UTF-8 of the texts that were turned into it."""
    var n = len(docs.starts)
    var owned = len(docs.owned)
    var from_owned = Int(docs.owned.unsafe_ptr())
    held = List[UInt64](length=2 + 2 * n + (owned + 7) // 8, fill=UInt64(0))
    var base = Int(held.unsafe_ptr())
    var words = _IntP(unsafe_from_address=base)
    words[unsafe_offset=0] = base + 16
    words[unsafe_offset=1] = base + 16 + 8 * n
    var to_owned = base + 16 + 16 * n
    if owned > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=to_owned), src=_U8P(unsafe_from_address=from_owned), count=owned)
    for r in range(n):  # small-loop(two words a document)
        var at = docs.starts[r]
        if owned > 0 and at >= from_owned and at < from_owned + owned:
            at += to_owned - from_owned
        words[unsafe_offset=2 + r] = at
        words[unsafe_offset=2 + n + r] = docs.sizes[r]
    _ = len(docs.owned)  # read through its address above
    return base


def table_reorder(keys: Int, info: Int, keyed: Int, rows: Int, order: List[Int]) raises:
    """A table X whose columns the call's names put into the fitted order (core/admission_feature_names.mojo
    `feature_names_reorder`: new column j is old column `order[j]`): its keyed columns' info rows take their new
    feature and, with their key rows, are put in ascending new-feature order again (the order the Gbdt member's walk
    reads), in place in the boundary's block. Once per call that reorders a table X by name; keyed x rows words moved
    once."""
    if keyed <= 0:
        return
    var cols = len(order)
    var new_of = List[Int](length=max(cols, 1), fill=-1)
    for j in range(cols):  # small-loop(the columns): the inverse permutation
        if order[j] >= 0 and order[j] < cols:
            new_of[order[j]] = j
    var ip = _I64P(unsafe_from_address=info)
    var new_feature = List[Int](length=keyed, fill=-1)
    var sorted_k = List[Int](capacity=keyed)
    for k in range(keyed):  # small-loop(the keyed columns): their new feature, insertion-sorted by it
        var f = Int(ip[unsafe_offset=k * TABLE_INFO_WORDS])
        var nf = new_of[f] if f >= 0 and f < cols else -1
        if nf < 0:
            raise Error("ValueError: mojolearn core: the column order leaves out table column " + String(f))
        new_feature[k] = nf
        var pos = len(sorted_k)
        sorted_k.append(k)
        while pos > 0 and new_feature[sorted_k[pos - 1]] > nf:  # small-loop(the keyed columns)
            sorted_k[pos] = sorted_k[pos - 1]
            pos -= 1
        sorted_k[pos] = k
    var old_info = List[Int64](length=keyed * TABLE_INFO_WORDS, fill=Int64(0))
    for w in range(keyed * TABLE_INFO_WORDS):  # small-loop(the info words)
        old_info[w] = ip[unsafe_offset=w]
    var old_keys = List[UInt64](unsafe_uninit_length=max(keyed * rows, 1))
    var kp = CategoryKeyPtr(unsafe_from_address=keys)
    var op = CategoryKeyPtr(unsafe_from_address=Int(old_keys.unsafe_ptr()))
    if rows > 0:
        unsafe_memcpy(dest=op, src=kp, count=keyed * rows)
    for i in range(keyed):  # driver-loop: over the keyed columns (one key row moved each)
        var k = sorted_k[i]
        if rows > 0:
            unsafe_memcpy(dest=kp.unsafe_offset(i * rows), src=op.unsafe_offset(k * rows), count=rows)
        ip[unsafe_offset=i * TABLE_INFO_WORDS] = Int64(new_feature[k])
        for w in range(1, TABLE_INFO_WORDS):  # small-loop(the info words)
            ip[unsafe_offset=i * TABLE_INFO_WORDS + w] = old_info[k * TABLE_INFO_WORDS + w]
    _ = len(old_keys)


def table_keys_of_column(dense: Int, rows: Int, cols: Int, feature: Int, keys: Int):
    """The keys of numeric column `feature` of a dense row-major float32 X (its float32 words, as the old door keyed
    a numeric column of a text X: `category_keys_from_f32`), rows across the workers: a categorical column of a table
    X that holds numbers only."""
    if rows <= 0:
        return
    var units = max(1, host_predict_task_count_work(rows, rows))
    var chunk = host_predict_chunk(rows, units)
    var sp = CategoryF32Ptr(unsafe_from_address=dense + 4 * feature)
    var kp = CategoryKeyPtr(unsafe_from_address=keys)

    def key_task(unit: Int) {imm chunk, imm rows, imm sp, imm kp, imm cols}:
        for r in range(unit * chunk, min((unit + 1) * chunk, rows)):
            kp[unsafe_offset=r] = category_key_f32(sp[unsafe_offset=r * cols])

    host_parallelize(key_task, units)
