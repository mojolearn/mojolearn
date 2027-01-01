# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COLUMNS OF TEXTS OF OneHotEncoder, OrdinalEncoder AND TargetEncoder (lanes w938, w938a, 2026-12-26).

A column of texts is coded once, on the host, where the caller's texts are, and everything after that is the program a
column of numbers runs. The admission of a table X (core/admission_table.mojo, the one reader of a table's cells) gives
each cell a 64-bit key; here a column's distinct texts are put into order, the column's cells in the dense float32 X
become the position of their text in that order (0, 1, ..., NaN for a missing cell, ENC_TEXT_UNKNOWN for a text the fit
did not see), and the encoder's own programs then read numbers: the category fit answers 0 .. k-1 as the column's
categories, and unknown values, infrequent categories, dropped ones and the missing category are what they are for
numbers, on every vendor's device and on the host. inverse_transform runs the program back to those positions and
answers their texts (`enc_texts_answer`).

  THE ORDER is the texts' UTF-8 byte order, which is their code-point order, Python's sorted() and numpy.unique's, by
  the one text-label encoder (core/member_labels.mojo); a `categories=` list keeps the caller's order, as scikit-learn
  does for texts. Neither depends on the rows' order, on the task count or on a hash.
  A MISSING CELL (None, NaN, pandas.NA, an Arrow null) is one category after every text. In an answer (`categories_`,
  `infrequent_categories_`, inverse_transform) it is the lone byte MEMBER_LABELS_TEXT_NA, which no text holds, so it is
  never the text "nan"; an adapter reads it as its language's missing value (Python's None).
  A COLUMN is texts or numbers, never both (scikit-learn: "Encoders require their input argument must be uniformly
  strings or numbers"). Fixed-width text (numpy U / S) is text here even when every cell spells a number.

Cost: nothing for an X that is no table, or a table of number columns (whether a table holds texts is decided at its
admission; the member makes one test a call). A column of texts pays, per call, one search a cell over its sorted keys,
across the workers; a fit also the sort of the keys and one read of each distinct text.
"""
from std.memory import bitcast
from core.admission_table import (
    table_refusal, table_column_texts, TABLE_INFO_WORDS, TABLE_INFO_GIVEN, TABLE_INFO_FIXED, TABLE_WHY_NONE,
)
from core.category_map import (
    CategoryKeyPtr, CategoryF32Ptr, CATEGORY_KEY_MISSING, CATEGORY_MAX_VALUES, CATEGORY_TAG_TEXT, category_code_of,
    category_distinct_sorted, category_key_text,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64
from core.member_labels import member_labels_encode_text, member_labels_text_values
from core.member_labels_types import MemberLabels, MEMBER_LABELS_TEXT, MEMBER_LABELS_TEXT_NA
from core.result_array import ResultArray, ResultNesting
from core.text_utf8 import text_utf8_first_invalid
from x_prep.encode_given import ENC_GIVEN_MISSING

#: what a text the fit did not see becomes in the dense X: no category (they are 0 .. k-1)
comptime ENC_TEXT_UNKNOWN = Float32(-1.0)

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct TextColumn(Copyable, Movable):
    """The fitted categories of one column: `text` False, a column of numbers (every list empty). `labels`: the
    category texts in category order; `keys` their keys ascending and `codes[r]` the position of the text of key r;
    `shown` / `rare`: `categories_[j]` and `infrequent_categories_[j]` as they are read, NUL-ended."""
    var text: Bool
    var labels: MemberLabels
    var keys: List[UInt64]
    var codes: List[Float32]
    var shown: List[UInt8]
    var rare: List[UInt8]

    def __init__(out self):
        self.text = False
        self.labels = MemberLabels(MEMBER_I64, List[UInt64]())
        self.keys = List[UInt64]()
        self.codes = List[Float32]()
        self.shown = List[UInt8]()
        self.rare = List[UInt8]()


struct GivenColumn(Copyable, Movable):
    """One list of the `categories` parameter: `values` as numbers (NaN for a missing value and for a text that is no
    number); `named`: it was given as texts, `texts[i]` with `flags[i]` (ENC_GIVEN_*)."""
    var named: Bool
    var values: List[Float32]
    var texts: List[String]
    var flags: List[Int]

    def __init__(out self):
        self.named = False
        self.values = List[Float32]()
        self.texts = List[String]()
        self.flags = List[Int]()


@always_inline
def _is_text(key: UInt64) -> Bool:
    return (key & CATEGORY_TAG_TEXT) != UInt64(0)


def _add_missing(mut shown: List[UInt8]):
    # the missing category of a column of texts, and its NUL (module note)
    shown.append(UInt8(MEMBER_LABELS_TEXT_NA))
    shown.append(UInt8(0))


def _index(mut column: TextColumn) -> Bool:
    """`keys` and `codes` of the category texts in `column.labels`; False when a text is there twice. Once per fit or
    import, over the categories."""
    var k = column.labels.count()
    var base = Int(column.labels.text.unsafe_ptr())
    var keys = List[UInt64](capacity=k)
    for c in range(k):  # driver-loop: over one column's category texts (feature metadata)
        var lo = Int(column.labels.words[c])
        var hi = Int(column.labels.words[c + 1]) if c + 1 < k else len(column.labels.text)
        keys.append(category_key_text(base + lo, hi - 1 - lo))
    column.keys = category_distinct_sorted(CategoryKeyPtr(unsafe_from_address=Int(keys.unsafe_ptr())), k)
    if len(column.keys) != k:
        return False
    column.codes = List[Float32](length=k, fill=Float32(0.0))
    var ascending = CategoryKeyPtr(unsafe_from_address=Int(column.keys.unsafe_ptr()))
    for c in range(k):  # driver-loop: over one column's category texts (feature metadata)
        column.codes[category_code_of(ascending, k, keys[c])] = Float32(c)
    return True


def _find_work(k: Int) -> Int:
    """The scalar operations of finding one key among k ascending ones (`category_code_of`): a key read, a comparison and the
    middle a halving, and the row's own reads and store."""
    var work = 8
    var remaining = k
    while remaining > 0:  # small-loop(the halvings of the categories: at most 64)
        work += 4
        remaining = remaining // 2
    return work


def _first_rows(keys: CategoryKeyPtr, n: Int, distinct: List[UInt64], skip: Int) -> List[Int]:
    """The lowest row that holds each of `distinct[skip ..]` (ascending; every key of `keys[0 .. n)` is among
    `distinct`). Each task lists the keys it meets first with their rows; the tasks are then read in row order, so the
    split moves nothing. One pass over the rows."""
    var k = len(distinct)
    var ascending = CategoryKeyPtr(unsafe_from_address=Int(distinct.unsafe_ptr()))
    var units = max(1, host_predict_task_count_work(n, n * _find_work(k)))
    var chunk = host_predict_chunk(n, units)
    var found = List[List[Int]](length=units, fill=List[Int]())

    def scan(u: Int) {mut found, imm keys, imm ascending, imm k, imm n, imm chunk}:
        var seen = List[UInt64](length=(k + 63) // 64, fill=UInt64(0))
        var own = List[Int]()
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native input marshaling: this task's rows
            var rank = category_code_of(ascending, k, keys[unsafe_offset=r])
            var bit = UInt64(1) << UInt64(rank & 63)
            if (seen[rank >> 6] & bit) == UInt64(0):
                seen[rank >> 6] = seen[rank >> 6] | bit
                own.append(rank)
                own.append(r)
        found[u] = own^

    host_parallelize(scan, units)
    _ = len(distinct)  # read through its address above
    var row_of = List[Int](length=k, fill=-1)
    for u in range(units):  # driver-loop: over the tasks, in row order
        for i in range(len(found[u]) // 2):  # small-loop(the keys one task met)
            if row_of[found[u][2 * i]] < 0:
                row_of[found[u][2 * i]] = found[u][2 * i + 1]
    var rows = List[Int](capacity=k - skip)
    for c in range(skip, k):  # driver-loop: over one column's distinct texts (feature metadata)
        rows.append(row_of[c])
    return rows^


def _code_column(keys: CategoryKeyPtr, n: Int, column: TextColumn, dst: Int, stride: Int):
    """`dst[r * stride]` = the position of cell r's text among the fitted categories (module note), rows across the
    workers."""
    var k = len(column.keys)
    var ascending = CategoryKeyPtr(unsafe_from_address=Int(column.keys.unsafe_ptr()))
    var codes = CategoryF32Ptr(unsafe_from_address=Int(column.codes.unsafe_ptr()))
    var dp = CategoryF32Ptr(unsafe_from_address=dst)
    var missing = bitcast[DType.float32](UInt32(0x7FC00000))
    var units = max(1, host_predict_task_count_work(n, n * _find_work(k)))  # (a row writes its own word)
    var chunk = host_predict_chunk(n, units)

    def code(u: Int) {imm keys, imm ascending, imm codes, imm dp, imm k, imm n, imm chunk, imm stride, imm missing}:
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native input marshaling: this task's rows
            var rank = category_code_of(ascending, k, keys[unsafe_offset=r])
            if rank < k:
                dp[unsafe_offset=r * stride] = codes[unsafe_offset=rank]
            else:
                dp[unsafe_offset=r * stride] = missing if keys[unsafe_offset=r] == CATEGORY_KEY_MISSING else ENC_TEXT_UNKNOWN

    host_parallelize(code, units)
    _ = len(column.keys)  # read through their addresses above
    _ = len(column.codes)


def _views_check(x: MemberMatrix, text: MemberMatrix, info: MemberMatrix, est: String) raises:
    if (not x.dense_host(MEMBER_F32) or not text.dense_host(MEMBER_I64) or text.cols != x.rows
            or not info.dense_host(MEMBER_I64) or info.rows != text.rows or info.cols != TABLE_INFO_WORDS):
        raise Error("mojolearn: internal error (please report it): a " + est + " member reads a table X as its dense host float32 X, its keys as keyed x "
                    + "rows and its info rows as keyed x " + String(TABLE_INFO_WORDS) + " dense host int64 views")


def _holds_text(keys: CategoryKeyPtr, n: Int, info: _I64P) raises -> Bool:
    """Whether a keyed column holds a text, after the refusal of a cell that is neither a text, a number nor missing.
    A column whose cells are all numbers answers from its info row (fixed-width text is text in every cell); one with
    None beside numbers (the dense X has NaN there) is looked through."""
    if Int(info[unsafe_offset=1]) == TABLE_WHY_NONE:
        return Int(info[unsafe_offset=TABLE_INFO_FIXED]) != 0
    if Int(info[unsafe_offset=4]) != TABLE_WHY_NONE:
        raise Error(table_refusal("X", Int(info[unsafe_offset=4]), Int(info[unsafe_offset=5]), Int(info[unsafe_offset=6]), Int(info[unsafe_offset=0])))
    # a row: one key read and tested; a task writes its own flag, and the answer is whether any is set
    var units = max(1, host_predict_task_count_work(n, 2 * n))
    var chunk = host_predict_chunk(n, units)
    var met = List[Bool](length=units, fill=False)

    def look(u: Int) {mut met, imm keys, imm n, imm chunk}:
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native input marshaling: this task's rows
            if _is_text(keys[unsafe_offset=r]):
                met[u] = True
                return

    host_parallelize(look, units)
    for u in range(units):  # driver-loop: over the tasks
        if met[u]:
            return True
    return False


def _given_texts(given: GivenColumn, j: Int, est: String) raises -> TextColumn:
    """Column j's `categories` list for a column of texts: its texts in the caller's order, a missing value last."""
    if not given.named:
        raise Error("TypeError: mojolearn: " + est + " categories[" + String(j) + "] holds numbers; X column " + String(j)
                    + " holds texts")
    var offsets = List[UInt64]()
    var text = List[UInt8]()
    for i in range(len(given.texts)):  # driver-loop: over one user category list
        if given.flags[i] == ENC_GIVEN_MISSING:
            if i != len(given.texts) - 1:
                raise Error("mojolearn: " + est + " categories[" + String(j) + "]: nan must be the last category")
            break
        offsets.append(UInt64(len(text)))
        var bytes = given.texts[i].as_bytes()
        for b in range(len(bytes)):  # small-loop(the bytes of one given text)
            if bytes[b] == 0:
                raise Error("ValueError: mojolearn: " + est + " categories[" + String(j) + "] has a text with a NUL "
                            + "character in it, which a category cannot hold")
            text.append(bytes[b])
        text.append(UInt8(0))
    var column = TextColumn()
    column.text = True
    column.labels = MemberLabels(offsets^, text^)
    if not _index(column):
        raise Error("ValueError: In column " + String(j) + ", the predefined categories contain duplicate elements.")
    return column^


def enc_texts_fit(x: MemberMatrix, text: MemberMatrix, info: MemberMatrix, est: String,
                  given: List[GivenColumn]) raises -> List[TextColumn]:
    """The fit of a table X (the call's `x`, `x_text`, `x_text_info`): one TextColumn a column, or an empty list when no
    column holds texts; each column of texts is coded in the dense X (the boundary's own copy, or a composition's of the
    entry's columns). `given`: the `categories` lists, one a column, empty for 'auto'. Once per fit."""
    _views_check(x, text, info, est)
    var n = x.rows
    var d = x.cols
    var columns = List[TextColumn](length=d, fill=TextColumn())
    var texts = False
    for q in range(info.rows):  # driver-loop: over the keyed columns (each one's rows run on every worker)
        var row = _I64P(unsafe_from_address=info.data).unsafe_offset(q * TABLE_INFO_WORDS)
        var keys = CategoryKeyPtr(unsafe_from_address=text.data).unsafe_offset(q * n)
        if not _holds_text(keys, n, row):
            continue
        texts = True
        var j = Int(row[unsafe_offset=0])
        # ascending keys: numbers, the missing key, texts
        var distinct = category_distinct_sorted(keys, n)
        var first = 0
        while not _is_text(distinct[first]):  # small-loop(at most one step past the first number)
            if distinct[first] != CATEGORY_KEY_MISSING:
                raise Error("TypeError: mojolearn: " + est + ": X column " + String(j) + " holds texts and numbers. "
                            + "Encoders require their input argument must be uniformly strings or numbers.")
            first += 1
        if len(distinct) > CATEGORY_MAX_VALUES:
            raise Error("ValueError: mojolearn: " + est + ": X column " + String(j) + " holds " + String(len(distinct))
                        + " distinct texts; a column has at most " + String(CATEGORY_MAX_VALUES) + " categories")
        if len(given) > 0:
            columns[j] = _given_texts(given[j], j, est)
        else:
            var rows = _first_rows(keys, n, distinct, first)
            var packed = table_column_texts(info, Int(row[unsafe_offset=TABLE_INFO_GIVEN]), rows)
            var ranks = List[Int32]()
            columns[j].text = True
            columns[j].labels = member_labels_encode_text(
                MemberMatrix(Int(packed.unsafe_ptr()), len(rows), 1, MEMBER_LABELS_TEXT), est, ranks)
            _ = len(packed)  # read through its address above
            if not _index(columns[j]):
                raise Error("RuntimeError: mojolearn: " + est + ": two texts of X column " + String(j) + " have one key")
        _code_column(keys, n, columns[j], x.data + 4 * j, d)
    if not texts:
        return List[TextColumn]()
    return columns^


def enc_texts_apply(columns: List[TextColumn], x: MemberMatrix, text: MemberMatrix, info: MemberMatrix,
                    est: String) raises:
    """A transform's X on the fitted `columns` (empty: every column was fitted on numbers): each column of texts coded in
    the dense X. A column is given as what it was fitted on, else refused. `text` not given: X is no table with a column
    of texts. Once per transform of a state with texts or of a table with texts."""
    var keyed = text.rows if text.given() else 0
    if keyed > 0:
        _views_check(x, text, info, est)
    var q = 0
    for j in range(x.cols):  # driver-loop: over the columns (each one's rows run on every worker)
        var fitted = len(columns) > 0 and columns[j].text
        var row = _I64P(unsafe_from_address=info.data).unsafe_offset(q * TABLE_INFO_WORDS)
        if q >= keyed or Int(row[unsafe_offset=0]) != j:  # (the info rows are in ascending column order)
            if fitted:
                raise Error("TypeError: mojolearn: X column " + String(j) + " holds numbers; " + est
                            + " was fitted on texts there")
            continue
        var keys = CategoryKeyPtr(unsafe_from_address=text.data).unsafe_offset(q * x.rows)
        q += 1
        var texts = _holds_text(keys, x.rows, row)
        if fitted:
            _code_column(keys, x.rows, columns[j], x.data + 4 * j, x.cols)
        elif texts:
            raise Error("TypeError: mojolearn: X column " + String(j) + " holds texts; " + est
                        + " was fitted on numbers there")


struct InverseBlocks(Movable):
    """Where inverse_transform's X says a column's INFREQUENT categories, for the cells its program answers no category
    for: column j of the answer is `width[j]` columns of X from `first[j]`; `rare[j]` -1: the column groups none. A
    OneHotEncoder's (`onehot`) infrequent column is the last of its block, chosen when it is above every other; an
    OrdinalEncoder's cell is the code `rare[j]`."""
    var onehot: Bool
    var first: List[Int]
    var width: List[Int]
    var rare: List[Int]

    def __init__(out self, onehot: Bool):
        self.onehot = onehot
        self.first = List[Int]()
        self.width = List[Int]()
        self.rare = List[Int]()


@always_inline
def _is_rare(xp: CategoryF32Ptr, onehot: Bool, width: Int, rare: Int) -> Bool:
    """Whether the block of `width` values at `xp` says its column's infrequent categories (`InverseBlocks`)."""
    if not onehot:
        return xp[unsafe_offset=0] == Float32(rare)
    for c in range(width - 1):  # (one row's block)
        if not (xp[unsafe_offset=width - 1] > xp[unsafe_offset=c]):
            return False
    return xp[unsafe_offset=width - 1] > Float32(0.0)


def _answer_codes(places: List[Float32], x: MemberMatrix, blocks: InverseBlocks, counts: List[Int], n: Int, d: Int,
                  first: Int, width: Int) -> List[Int32]:
    """The entries of `_answer_labels` that columns `first` .. `first + width` of the n x d `places` name, row by row:
    a category's place, or past the k categories the missing one (k: NaN, no category) or the infrequent ones (k + 1).
    Rows across the workers."""
    var codes = List[Int32](unsafe_uninit_length=max(n * width, 1))  # every code is written below
    # a cell: its place read, tested, converted and stored where no other cell writes (an infrequent category's block is
    # read for a missing place alone)
    var units = max(1, host_predict_task_count_work(n, n * width * 4))
    var chunk = host_predict_chunk(n, units)
    var out = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(codes.unsafe_ptr()))
    var given = CategoryF32Ptr(unsafe_from_address=x.data)
    var across = x.cols

    def fill(u: Int) {imm places, imm blocks, imm counts, imm out, imm given, imm across, imm n, imm d, imm first,
                      imm width, imm chunk}:
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native output marshaling: this task's rows
            for t in range(width):
                var j = first + t
                var place = places[r * d + j]
                if place == place:
                    out[unsafe_offset=r * width + t] = Int32(place)
                elif blocks.rare[j] >= 0 and _is_rare(given.unsafe_offset(r * across + blocks.first[j]), blocks.onehot,
                                                      blocks.width[j], blocks.rare[j]):
                    out[unsafe_offset=r * width + t] = Int32(counts[j] + 1)
                else:
                    out[unsafe_offset=r * width + t] = Int32(counts[j])

    host_parallelize(fill, units)
    return codes^


def _answer_labels(column: TextColumn) -> MemberLabels:
    """The texts inverse_transform answers for one column: its categories, the missing one and scikit-learn's name of the
    infrequent ones."""
    var labels = MemberLabels(MEMBER_LABELS_TEXT, column.labels.words.copy())
    labels.text = column.labels.text_bytes()
    labels.words.append(UInt64(len(labels.text)))
    _add_missing(labels.text)
    labels.words.append(UInt64(len(labels.text)))
    var rare = String("infrequent_sklearn")
    var bytes = rare.as_bytes()
    for b in range(len(bytes)):  # small-loop(the bytes of one name)
        labels.text.append(bytes[b])
    labels.text.append(UInt8(0))
    return labels^


def enc_texts_answer(columns: List[TextColumn], places: List[Float32], x: MemberMatrix, blocks: InverseBlocks, n: Int,
                     sink: Int) raises:
    """inverse_transform of a state fitted on a column of texts, from the n x d values `places` the encoder's inverse
    program wrote (a text's place among its column's categories; a number itself): appended to the result list at `sink`
    as "inverse_transform". Every column texts: ONE n x d TEXT field. Texts and numbers: a LIST of the columns, each in
    its own type (n texts, or n float32), as `categories_` answers them; no array holds both. A cell whose category was
    missing, or that names none (scikit-learn's None), is the missing text; one of the infrequent categories
    "infrequent_sklearn". Once per call; the cells across the workers."""
    var d = len(columns)
    var result = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=sink)
    var name = String("inverse_transform")
    var labels = List[MemberLabels](capacity=d)
    var counts = List[Int](capacity=d)
    var whole = True
    for j in range(d):  # driver-loop: over the fitted columns (feature metadata)
        whole = whole and columns[j].text
        counts.append(columns[j].labels.count())
        labels.append(_answer_labels(columns[j]) if columns[j].text else MemberLabels(MEMBER_I64, List[UInt64]()))
    if whole:
        var codes = _answer_codes(places, x, blocks, counts, n, d, 0, d)
        var texts = member_labels_text_values(labels, Int(codes.unsafe_ptr()), MEMBER_I32, n, d)
        _ = len(codes)  # read through its address above
        result[].append(ResultArray(name^, MEMBER_LABELS_TEXT, 2, n, d, texts^))
        return
    var nesting = ResultNesting()
    nesting.as_list(name, d)
    for j in range(d):  # driver-loop: over the fitted columns (each one's rows run on every worker)
        if columns[j].text:
            var one: List[MemberLabels] = [labels[j].copy()]
            var codes = _answer_codes(places, x, blocks, counts, n, d, j, 1)
            var texts = member_labels_text_values(one, Int(codes.unsafe_ptr()), MEMBER_I32, n, 1)
            _ = len(codes)  # read through its address above
            result[].append(ResultArray(name + "." + String(j), MEMBER_LABELS_TEXT, 1, n, 0, texts^))
        else:
            result[].append(ResultArray(name + "." + String(j), MEMBER_F32, 1, n, 0, _column_bytes(places, n, d, j)))
    var declared = nesting.fields()
    for q in range(len(declared)):  # small-loop(the three nesting fields)
        result[].append(declared[q].copy())


def _column_bytes(places: List[Float32], n: Int, d: Int, j: Int) -> List[UInt8]:
    """Column j of the n x d `places` as the bytes of n float32 values, rows across the workers."""
    var bytes = List[UInt8](unsafe_uninit_length=max(n, 1) * 4)  # every value is written below (n 0: none is read)
    var out = CategoryF32Ptr(unsafe_from_address=Int(bytes.unsafe_ptr()))
    var units = max(1, host_predict_task_count_work(n, 2 * n))  # a row: one word read and stored in its own place
    var chunk = host_predict_chunk(n, units)

    def fill(u: Int) {imm places, imm out, imm n, imm d, imm j, imm chunk}:
        for r in range(u * chunk, min((u + 1) * chunk, n)):  # native output marshaling: this task's rows
            out[unsafe_offset=r] = places[r * d + j]

    host_parallelize(fill, units)
    return bytes^


def enc_text_code(column: TextColumn, text: String) -> Float32:
    """The position of `text` among a column's categories, ENC_TEXT_UNKNOWN when it is none (a given drop value)."""
    var bytes = text.as_bytes()
    var key = category_key_text(Int(bytes.unsafe_ptr()), len(bytes))
    _ = len(bytes)  # read through its address above: named again after the call
    _ = text.byte_length()
    var k = len(column.keys)
    var rank = category_code_of(CategoryKeyPtr(unsafe_from_address=Int(column.keys.unsafe_ptr())), k, key)
    return column.codes[rank] if rank < k else ENC_TEXT_UNKNOWN


def enc_texts_shown(mut column: TextColumn, size: Int, rare: List[Int]):
    """`shown` and `rare` of a column of texts with `size` categories (one more than its texts: the missing one) and the
    infrequent ones at `rare`. Once per fit or import."""
    var k = column.labels.count()
    column.shown = column.labels.text_bytes()
    if size > k:
        _add_missing(column.shown)
    column.rare = List[UInt8]()
    for i in range(len(rare)):  # driver-loop: over one column's infrequent categories
        if rare[i] < k:
            column.rare.extend(column.labels.text_item(rare[i]))
        else:
            _add_missing(column.rare)


def enc_texts_words(columns: List[TextColumn]) -> List[UInt8]:
    """The columns as a saved state holds them: per column one byte, 1 for texts and 0 for numbers, and after a 1 its
    categories as they are shown (`enc_texts_shown`, made before this): each text with its NUL, then the missing one's
    byte and NUL when there is one. Empty for an empty list. Once per fit or import."""
    var words = List[UInt8]()
    for j in range(len(columns)):  # driver-loop: over the fitted columns
        words.append(UInt8(1) if columns[j].text else UInt8(0))
        if columns[j].text:
            words.extend(Span(columns[j].shown))
    return words^


def enc_texts_parse(words: List[UInt8], sizes: List[Float32], mut columns: List[TextColumn]) -> Bool:
    """`enc_texts_words` read back for columns of `sizes[j]` categories; False when the bytes are not that (a file may
    hold anything): a text that is not valid UTF-8, one that is there twice, or a missing category that is not the last.
    Once per import."""
    columns = List[TextColumn]()
    var at = 0
    for j in range(len(sizes)):  # driver-loop: over the fitted columns
        if at >= len(words) or words[at] > 1:
            return False
        var column = TextColumn()
        column.text = words[at] == 1
        at += 1
        if column.text:
            var offsets = List[UInt64]()
            var text = List[UInt8]()
            var size = Int(sizes[j])
            for c in range(size):  # driver-loop: over one column's categories
                var start = at
                while at < len(words) and words[at] != 0:  # small-loop(the bytes of one text)
                    at += 1
                if at >= len(words):
                    return False
                var nbytes = at - start
                at += 1
                if nbytes == 1 and Int(words[start]) == MEMBER_LABELS_TEXT_NA:
                    if c != size - 1:
                        return False
                    break
                if text_utf8_first_invalid(Int(words.unsafe_ptr()) + start, nbytes) >= 0:
                    return False
                offsets.append(UInt64(len(text)))
                for b in range(start, at):  # small-loop(the bytes of one text and its NUL)
                    text.append(words[b])
            column.labels = MemberLabels(offsets^, text^)
            if not _index(column):
                return False
        columns.append(column^)
    return at == len(words)
