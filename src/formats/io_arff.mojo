# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARFF FILES (scipy.io.arff.loadarff; savearff, which SciPy has not), by the format's public description (Weka's Attribute-Relation
File Format).

THE FILE. Lines that start with % are comments. `@relation <name>`, an `@attribute <name> <type>` a column, `@data`, then a line a
sample, its values with commas between them (or blanks, in a line without a comma). A name or a value with blanks stands in quotes, in
which a backslash stands before a quote or a backslash, and \\n, \\r and \\t are a line end, a carriage return and a tab.
A type is numeric (real, integer); string; nominal: its values in braces; date and a pattern (yyyy, yy, MM, dd, HH, mm, ss, other
characters as they are, letters among them in single quotes), yyyy-MM-dd'T'HH:mm:ss where none is given; or relational: the
@attribute lines up to `@end <name>` are the columns of a table, and a sample's value is that table's lines in quotes.
? is a missing value.

THE ANSWER. `data` maps a column's name to its values: float64, a missing one NaN; texts, a missing one '?'; for dates the text of
numpy.datetime64 in the pattern's finest unit, a missing one 'NaT'; for tables a list with a mapping a sample. `meta` has the
relation's name, the columns' names and types and the values of each nominal one. SciPy's one record array holds what `data` does.
String columns are read, which SciPy refuses. Sparse rows ({index value, ..}) are refused, as in SciPy ("It cannot read files with
sparse data"), and a date with a time zone, too.

The samples are cut into parts at line ends, a task a part over the host's cores, on the way in and on the way out. No state."""
from std.collections import Dict
from std.math import nan
from std.memory import bitcast
from core.fn_entry_kit import FN_F32, FN_F64, FN_I64, FN_TEXT, FnArray
from core.host_column import host_items
from core.result_keys import answer_text_key
from core.result_words import result_words
from formats.io_market import MM_INTEGER, MM_REAL, NumbersWritten
from formats.io_words import IoAnswer, io_texts_given
from formats.sparse_values import values_dtype_is_real, words_given
from formats.svmlight import svm_number
from formats.text_parts import io_blank, io_cuts, io_joined, io_line_end, io_text

comptime ARFF_NUMERIC = 0
comptime ARFF_NOMINAL = 1
comptime ARFF_STRING = 2
comptime ARFF_DATE = 3
comptime ARFF_RELATIONAL = 4

#: a step of a date's pattern that reads a number: this, and 8 times which of the six it is (year .. second), and its digits at most
comptime _READS = 256
#: the samples of one task of the writer
comptime _WRITTEN = 1 << 12


def _refused(text: String) -> Error:
    return Error("ParseArffError: mojolearn.io.arff.loadarff: " + text)


# ---------------------------------------------------------------- dates


struct DatePattern(Copyable, Movable):
    """A date column's pattern as steps: a byte that stands as it is, or a number to read (_READS)."""
    var steps: List[Int]
    #: the finest of the numbers: 0 year .. 5 second
    var finest: Int

    def __init__(out self):
        """No pattern."""
        self.steps = List[Int]()
        self.finest = -1

    def __init__(out self, pattern: String) raises:
        self.steps = List[Int]()
        self.finest = -1
        var p = pattern.as_bytes()
        var letters = String("yMdHms")
        var known = letters.as_bytes()
        var j = 0
        while j < len(p):  # small-loop(a pattern's characters)
            var c = p[j]
            if c == UInt8(39):  # what stands between single quotes stands as it is
                j += 1
                while j < len(p) and p[j] != UInt8(39):  # small-loop(the same)
                    self.steps.append(Int(p[j]))
                    j += 1
                j += 1
                continue
            if not ((c >= UInt8(65) and c <= UInt8(90)) or (c >= UInt8(97) and c <= UInt8(122))):
                self.steps.append(Int(c))
                j += 1
                continue
            var run = 0
            while j < len(p) and p[j] == c:  # small-loop(the same)
                run += 1
                j += 1
            var which = -1
            for k in range(6):  # small-loop(the six numbers)
                if known[k] == c:
                    which = k
            if which < 0 or run > (4 if which == 0 else 2) or (which == 0 and run % 2 == 1):
                raise _refused("the date pattern '" + pattern + "' holds '" + chr(Int(c)) + "', which is not read: yyyy, yy, MM, dd, HH, "
                               + "mm and ss are")
            self.steps.append(_READS + 8 * which + (run if which == 0 else 2))
            self.finest = max(self.finest, which)
        if self.finest < 0:
            raise _refused("the date pattern '" + pattern + "' has no year, month, day, hour, minute or second")

    def read_date(self, word: String) raises -> String:
        """The date `word` as the text of numpy.datetime64 in the finest unit; what the pattern does not say is of 1900-01-01."""
        var w = word.as_bytes()
        var number: List[Int] = [1900, 1, 1, 0, 0, 0]
        var i = 0
        for k in range(len(self.steps)):  # small-loop(a pattern's steps)
            var step = self.steps[k]
            if step < _READS:
                if i >= len(w) or Int(w[i]) != step:
                    raise _refused("the date '" + word + "' is not written by its column's pattern")
                i += 1
                continue
            var which = (step - _READS) // 8
            var most = (step - _READS) % 8
            var first = i
            var x = 0
            while i < len(w) and i - first < most and w[i] >= UInt8(48) and w[i] <= UInt8(57):  # small-loop(at most four digits)
                x = 10 * x + Int(w[i]) - 48
                i += 1
            if i == first or (which == 0 and i - first != most):
                raise _refused("the date '" + word + "' is not written by its column's pattern")
            if which == 0 and most == 2:
                x += 1900 if x > 68 else 2000  # (the century of POSIX's %y)
            number[which] = x
        if i != len(w):
            raise _refused("the date '" + word + "' is not written by its column's pattern")
        var leap = number[0] % 4 == 0 and (number[0] % 100 != 0 or number[0] % 400 == 0)
        var days = 31
        if number[1] == 2:
            days = 29 if leap else 28
        elif number[1] == 4 or number[1] == 6 or number[1] == 9 or number[1] == 11:
            days = 30
        if (number[0] < 1 or number[1] < 1 or number[1] > 12 or number[2] < 1 or number[2] > days or number[3] > 23 or number[4] > 59
                or number[5] > 59):
            raise _refused("'" + word + "' is no date")
        var text = _digits_of(number[0], 4)
        for k in range(1, self.finest + 1):  # small-loop(the finer numbers)
            text += String("-") if k < 3 else (String("T") if k == 3 else String(":"))
            text += _digits_of(number[k], 2)
        return text


def _digits_of(x: Int, width: Int) -> String:
    """x with zeros before it."""
    var text = String(x)
    while text.byte_length() < width:  # small-loop(at most three zeros)
        text = "0" + text
    return text


# ---------------------------------------------------------------- words


struct _Column(Copyable, Movable):
    var name: String
    var kind: Int
    #: a nominal column's values, in the file's order
    var values: List[String]
    var pattern: DatePattern
    #: a relational column's place among the file's tables
    var table: Int

    def __init__(out self, var name: String, kind: Int):
        self.name = name^
        self.kind = kind
        self.values = List[String]()
        self.pattern = DatePattern()
        self.table = -1


def _word(data: List[UInt8], mut at: Int, stop: Int, comma: Bool) raises -> String:
    """The value at `at`, which moves past it and its delimiter (a comma, or blanks): in quotes (module note), or up to the
    delimiter."""
    while at < stop and io_blank(data[at]):  # small-loop(the blanks)
        at += 1
    if at >= stop:
        return String()
    var quote = data[at]
    if quote == UInt8(34) or quote == UInt8(39):
        at += 1
        var bytes = List[UInt8]()
        while at < stop and data[at] != quote:  # small-loop(a value's bytes)
            var c = data[at]
            if c == UInt8(92) and at + 1 < stop:
                at += 1
                c = data[at]
                if c == UInt8(110):  # \n
                    c = UInt8(10)
                elif c == UInt8(114):  # \r
                    c = UInt8(13)
                elif c == UInt8(116):  # \t
                    c = UInt8(9)
            bytes.append(c)
            at += 1
        if at >= stop:
            raise _refused("a quote is not closed")
        at += 1
        while at < stop and io_blank(data[at]):  # small-loop(the blanks)
            at += 1
        if comma and at < stop:
            if data[at] != UInt8(44):
                raise _refused("a quoted value is not followed by a comma")
            at += 1
        return io_text(bytes, 0, len(bytes))
    var first = at
    while at < stop and (data[at] != UInt8(44) if comma else not io_blank(data[at])):  # small-loop(a value's bytes)
        at += 1
    var end = at
    while end > first and io_blank(data[end - 1]):  # small-loop(the blanks)
        end -= 1
    if at < stop:
        at += 1
    return io_text(data, first, end)


def _nominal(data: List[UInt8], start: Int, stop: Int) raises -> List[String]:
    """The values between the braces of data[start:stop]."""
    var end = stop
    while end > start and data[end - 1] != UInt8(125):  # small-loop(what follows the brace)
        end -= 1
    if end == start:
        raise _refused("a nominal type has no closing brace")
    var values = List[String]()
    var at = start + 1
    while at < end - 1:  # small-loop(the values)
        values.append(_word(data, at, end - 1, True))
    return values^


def _typed(var name: String, data: List[UInt8], start: Int, stop: Int) raises -> _Column:
    """The column `name` of the type data[start:stop] states."""
    var at = start
    while at < stop and io_blank(data[at]):  # small-loop(the blanks)
        at += 1
    if at >= stop:
        raise _refused("the column '" + name + "' has no type")
    if data[at] == UInt8(123):  # {
        var column = _Column(name^, ARFF_NOMINAL)
        column.values = _nominal(data, at, stop)
        return column^
    var kind = _word(data, at, stop, False).lower()
    if kind == "numeric" or kind == "real" or kind == "integer":
        return _Column(name^, ARFF_NUMERIC)
    if kind == "string":
        return _Column(name^, ARFF_STRING)
    if kind == "relational":
        return _Column(name^, ARFF_RELATIONAL)
    if kind == "date":
        var pattern = _word(data, at, stop, False)
        var column = _Column(name^, ARFF_DATE)
        column.pattern = DatePattern(pattern if pattern.byte_length() > 0 else String("yyyy-MM-dd'T'HH:mm:ss"))
        return column^
    raise _refused("the type '" + kind + "' of the column '" + name + "' is not known")


# ---------------------------------------------------------------- reading


struct _Head(Movable):
    """The relation's name, the columns, those of each relational column's table, and where the samples begin."""
    var relation: String
    var columns: List[_Column]
    var tables: List[List[_Column]]
    var body: Int

    def __init__(out self, data: List[UInt8]) raises:
        self.relation = String()
        self.columns = List[_Column]()
        self.tables = List[List[_Column]]()
        self.body = -1
        var inside = False  # the lines of a relational column's table
        var stop = len(data)
        var at = 0
        while at < stop and self.body < 0:  # small-loop(the header's lines)
            var end = io_line_end(data, at, stop)
            var i = at
            while i < end and io_blank(data[i]):  # small-loop(the blanks)
                i += 1
            var next = min(end + 1, stop)
            if i < end and data[i] == UInt8(64):  # @
                var word = _word(data, i, end, False).lower()
                if word == "@relation":
                    self.relation = _word(data, i, end, False)
                elif word == "@attribute":
                    var name = _word(data, i, end, False)
                    var column = _typed(name^, data, i, end)
                    if inside and column.kind == ARFF_RELATIONAL:
                        raise Error("NotImplementedError: mojolearn.io.arff.loadarff: the table '" + column.name + "' stands inside another "
                                    + "table; one level is read")
                    if inside:
                        self.tables[len(self.tables) - 1].append(column^)
                    else:
                        if column.kind == ARFF_RELATIONAL:
                            column.table = len(self.tables)
                            self.tables.append(List[_Column]())
                            inside = True
                        self.columns.append(column^)
                elif word == "@end" and inside:
                    inside = False
                elif word == "@data" and not inside:
                    self.body = next
                else:
                    raise _refused("the header's word '" + word + "' is not @relation, @attribute or @data, or stands inside a table")
            elif i < end and data[i] != UInt8(37):
                raise _refused("the header has a line that is no comment and starts with no @")
            at = next
        if self.body < 0:
            raise _refused("the file has no @data")
        if len(self.columns) == 0:
            raise _refused("the file has no @attribute")
        _apart(self.columns)
        for k in range(len(self.tables)):  # small-loop(the tables)
            if len(self.tables[k]) == 0:
                raise _refused("a relational column has no @attribute")
            _apart(self.tables[k])


def _apart(columns: List[_Column]) raises:
    """Whether the columns' names differ."""
    for k in range(len(columns)):  # small-loop(the columns)
        for j in range(k):  # small-loop(those before it)
            if columns[j].name == columns[k].name:
                raise _refused("two columns have the name '" + columns[k].name + "'")


struct _Part(Copyable, Movable):
    """The samples of one part of the file: the numbers and the texts, a sample after another."""
    var numbers: List[Float64]
    var texts: List[String]
    var samples: Int
    var refusal: String

    def __init__(out self):
        self.numbers = List[Float64]()
        self.texts = List[String]()
        self.samples = 0
        self.refusal = String()


def _has_comma(data: List[UInt8], start: Int, stop: Int) -> Bool:
    """Whether a comma stands in the line outside quotes."""
    var quote = UInt8(0)
    var i = start
    while i < stop:  # small-loop(a line's bytes)
        if quote != UInt8(0):
            if data[i] == UInt8(92):
                i += 1  # (what a backslash stands before closes no quote)
            elif data[i] == quote:
                quote = UInt8(0)
        elif data[i] == UInt8(34) or data[i] == UInt8(39):
            quote = data[i]
        elif data[i] == UInt8(44):
            return True
        i += 1
    return False


def _holds(values: List[String], word: String) -> Bool:
    for k in range(len(values)):  # small-loop(a nominal column's values)
        if values[k] == word:
            return True
    return False


def _read_part(data: List[UInt8], start: Int, stop: Int, columns: List[_Column]) raises -> _Part:
    var part = _Part()
    var at = start
    while at < stop:  # native data loop (this part's lines)
        var end = io_line_end(data, at, stop)
        var i = at
        at = end + 1
        while i < end and io_blank(data[i]):  # small-loop(the blanks)
            i += 1
        if i >= end or data[i] == UInt8(37):
            continue
        if data[i] == UInt8(123):
            raise Error("NotImplementedError: mojolearn.io.arff.loadarff: sparse rows, {index value, ..}, are not read")
        var comma = _has_comma(data, i, end)
        for c in range(len(columns)):  # small-loop(the columns)
            if i >= end and not (comma and c == len(columns) - 1):
                raise _refused("a sample has " + String(c) + " values, not " + String(len(columns)))
            var word = _word(data, i, end, comma)
            ref column = columns[c]
            if column.kind == ARFF_NUMERIC:
                if word == "?":
                    part.numbers.append(nan[DType.float64]())
                else:
                    var bytes = List[UInt8](capacity=word.byte_length() + 1)
                    bytes.extend(word.as_bytes())
                    part.numbers.append(svm_number(bytes, 0, len(bytes)))
                continue
            if column.kind == ARFF_NOMINAL and word != "?" and not _holds(column.values, word):
                raise _refused("'" + word + "' is no value of the nominal column '" + column.name + "'")
            if column.kind == ARFF_DATE:
                word = column.pattern.read_date(word) if word != "?" else String("NaT")
            part.texts.append(word^)
        while i < end and io_blank(data[i]):  # small-loop(the blanks)
            i += 1
        if i < end:
            raise _refused("a sample has more than " + String(len(columns)) + " values")
        part.samples += 1
    return part^


def _columns_into(mut answer: IoAnswer, path: String, columns: List[_Column], parts: List[_Part]) raises:
    """The columns that hold numbers or texts as the fields under `path`, their samples in the parts' order."""
    var count = len(parts)
    var samples = 0
    var firsts = List[Int](length=count, fill=0)
    for t in range(count):  # driver-loop: over the parts
        firsts[t] = samples
        samples += parts[t].samples
    var numeric = 0
    for c in range(len(columns)):  # small-loop(the columns)
        numeric += 1 if columns[c].kind == ARFF_NUMERIC else 0
    var worded = len(columns) - numeric
    var number_at = 0
    var text_at = 0
    for c in range(len(columns)):  # driver-loop: over the columns (a field each)
        var name = path + "." + answer_text_key(columns[c].name)
        if columns[c].kind == ARFF_NUMERIC:
            var values = List[Float64](length=samples, fill=0.0)

            def fill(t: Int) {mut values, imm parts, imm firsts, imm numeric, imm number_at}:
                for i in range(parts[t].samples):  # this part's samples
                    values[firsts[t] + i] = parts[t].numbers[i * numeric + number_at]

            host_items(fill, count, samples)
            answer.put(result_words(name^, values))
            number_at += 1
            continue
        if columns[c].kind != ARFF_RELATIONAL:
            answer.texts(name, _texts_of(parts, firsts, samples, worded, text_at))
        text_at += 1


def _texts_of(parts: List[_Part], firsts: List[Int], samples: Int, worded: Int, text_at: Int) -> List[String]:
    """Column `text_at` of the `worded` that hold texts, whole."""
    var texts = List[String](length=samples, fill=String())

    def fill_texts(t: Int) {mut texts, imm parts, imm firsts, imm worded, imm text_at}:
        for i in range(parts[t].samples):  # this part's samples
            texts[firsts[t] + i] = parts[t].texts[i * worded + text_at]

    host_items(fill_texts, len(parts), 16 * samples)
    return texts^


def _table_into(mut answer: IoAnswer, path: String, columns: List[_Column], texts: List[String]) raises:
    """A relational column: each sample's table, read from its text, as item k of the list `path`."""
    var n = len(texts)
    answer.nesting.as_list(path, n)
    var tables = List[_Part](length=n, fill=_Part())
    var work = 0
    for k in range(n):  # small-loop(the samples of a column of tables)
        work += texts[k].byte_length()

    def one(k: Int) {mut tables, imm texts, imm columns}:
        try:
            if texts[k] != "?":
                var bytes = List[UInt8](capacity=texts[k].byte_length() + 1)
                bytes.extend(texts[k].as_bytes())
                tables[k] = _read_part(bytes, 0, len(bytes), columns)
        except problem:
            tables[k].refusal = String(problem)

    host_items(one, n, 16 * work)
    for k in range(n):  # driver-loop: over the samples' tables
        if tables[k].refusal.byte_length() > 0:
            raise Error(tables[k].refusal)
        var own: List[_Part] = [tables[k].copy()]
        _columns_into(answer, path + "." + String(k), columns, own)


def arff_read(mut answer: IoAnswer, data: List[UInt8]) raises:
    """loadarff: `data` and `meta`."""
    var head = _Head(data)
    var stop = len(data)
    var cuts = io_cuts(data, head.body, stop)
    var count = len(cuts) - 1
    var parts = List[_Part](length=count, fill=_Part())

    def one(t: Int) {mut parts, imm data, imm cuts, imm head}:
        try:
            parts[t] = _read_part(data, cuts[t], cuts[t + 1], head.columns)
        except problem:
            parts[t].refusal = String(problem)

    host_items(one, count, stop - head.body)
    var samples = 0
    var firsts = List[Int](length=count, fill=0)
    for t in range(count):  # driver-loop: over the parts
        if parts[t].refusal.byte_length() > 0:
            raise Error(parts[t].refusal)
        firsts[t] = samples
        samples += parts[t].samples
    _columns_into(answer, "data", head.columns, parts)
    var worded = 0
    for c in range(len(head.columns)):  # small-loop(the columns)
        worded += 1 if head.columns[c].kind != ARFF_NUMERIC else 0
    var text_at = 0
    for c in range(len(head.columns)):  # driver-loop: over the columns that hold tables
        if head.columns[c].kind == ARFF_RELATIONAL:
            _table_into(answer, "data." + answer_text_key(head.columns[c].name), head.tables[head.columns[c].table],
                        _texts_of(parts, firsts, samples, worded, text_at))
        text_at += 1 if head.columns[c].kind != ARFF_NUMERIC else 0
    _meta(answer, head)


def _kind_name(kind: Int) -> String:
    if kind == ARFF_NUMERIC:
        return "numeric"
    if kind == ARFF_NOMINAL:
        return "nominal"
    if kind == ARFF_DATE:
        return "date"
    return "relational" if kind == ARFF_RELATIONAL else "string"


def _meta(mut answer: IoAnswer, head: _Head):
    """The fields of `meta`."""
    answer.text("meta.name", head.relation)
    var names = List[String]()
    var types = List[String]()
    var nominal = 0
    for c in range(len(head.columns)):  # small-loop(the columns)
        names.append(head.columns[c].name)
        types.append(_kind_name(head.columns[c].kind))
        if head.columns[c].kind == ARFF_NOMINAL:
            answer.texts("meta.values." + answer_text_key(head.columns[c].name), head.columns[c].values)
            nominal += 1
    if nominal == 0:
        answer.nesting.as_empty_mapping("meta.values")
    answer.texts("meta.names", names)
    answer.texts("meta.types", types)


# ---------------------------------------------------------------- writing


def _not_written(text: String) -> Error:
    return Error("ValueError: mojolearn.io.arff.savearff: " + text)


def _quoted(text: String) -> String:
    """A name or a value as the reader reads it back: in quotes where it is empty, is ? or holds what ends a value."""
    var bytes = text.as_bytes()
    var plain = len(bytes) > 0 and text != "?"
    for k in range(len(bytes)):  # small-loop(a value's bytes)
        var c = bytes[k]
        if (c <= UInt8(32) or c == UInt8(34) or c == UInt8(37) or c == UInt8(39) or c == UInt8(44) or c == UInt8(92) or c == UInt8(123)
                or c == UInt8(125)):
            plain = False
    if plain:
        return text
    var made = String("'")
    for part in text.codepoint_slices():  # small-loop(a value's characters)
        if part == "'" or part == "\\":
            made += "\\" + String(part)
        elif part == "\n":
            made += "\\n"
        elif part == "\r":
            made += "\\r"
        elif part == "\t":
            made += "\\t"
        else:
            made += String(part)
    return made + "'"


struct _Written(Copyable, Movable):
    """A column to write: its type's text, and its values as words (float64 bits, or int64's) or as texts."""
    var kind_text: String
    var words: List[UInt64]
    var numbers: NumbersWritten
    var texts: List[String]
    var worded: Bool

    def __init__(out self):
        self.kind_text = String("numeric")
        self.words = List[UInt64]()
        self.numbers = NumbersWritten(MM_REAL, False, False, 0)
        self.texts = List[String]()
        self.worded = False


def _written(name: String, x: FnArray, stated: String) raises -> _Written:
    """The array of the column `name` under the type `stated` ("": numeric for numbers, nominal for texts)."""
    var made = _Written()
    if x.rank() > 1:
        raise _not_written("the column '" + name + "' has " + String(x.rank()) + " dimensions, not 1")
    var kind = String(stated.strip())
    if (x.dtype & 255) != FN_TEXT:
        var word = kind.lower()
        if word != "" and word != "numeric" and word != "real" and word != "integer":
            raise _not_written("the column '" + name + "' holds numbers and its type is stated as '" + kind + "'")
        if word != "":
            made.kind_text = word
        var integer = not values_dtype_is_real(x.dtype)
        made.numbers = NumbersWritten(MM_INTEGER if integer else MM_REAL, integer, x.dtype == FN_F32, 0)
        made.words = words_given(x.address, x.dtype, x.count(), FN_I64 if integer else FN_F64)
        return made^
    made.worded = True
    made.texts = io_texts_given(x)
    var column = _Column(name.copy(), ARFF_NOMINAL)
    if kind != "" and kind.lower() != "nominal":
        var bytes = List[UInt8]()
        bytes.extend(kind.as_bytes())
        column = _typed(name.copy(), bytes, 0, len(bytes))
        if column.kind == ARFF_NUMERIC or column.kind == ARFF_RELATIONAL:
            raise _not_written("the column '" + name + "' holds texts and its type is stated as '" + kind + "'")
    else:
        var seen = Dict[String, Bool]()
        for k in range(len(made.texts)):  # native data loop (the values in the order they are first met: one pass)
            if made.texts[k] != "?" and made.texts[k] not in seen:
                seen[made.texts[k]] = True
                column.values.append(made.texts[k])
    if column.kind == ARFF_STRING:
        made.kind_text = "string"
    elif column.kind == ARFF_DATE:
        made.kind_text = kind
        for k in range(len(made.texts)):  # native data loop (one pass: each date is one of the pattern's)
            if made.texts[k] == "NaT":
                made.texts[k] = "?"
            elif made.texts[k] != "?":
                _ = column.pattern.read_date(made.texts[k])
    else:
        made.kind_text = "{"
        var held = Dict[String, Bool]()
        for k in range(len(column.values)):  # small-loop(a nominal column's values)
            made.kind_text += ("," if k > 0 else "") + _quoted(column.values[k])
            held[column.values[k]] = True
        made.kind_text += "}"
        for k in range(len(made.texts)):  # native data loop (one pass: each value is one of the type's)
            if made.texts[k] != "?" and made.texts[k] not in held:
                raise _not_written("'" + made.texts[k] + "' is no value of the nominal column '" + name + "'")
    return made^


def arff_write(names: List[String], arrays: List[FnArray], relation: String, types: List[String]) raises -> List[UInt8]:
    """savearff's bytes: a column for each array, in their order. `types`: of each column its type as the file has it, or "" (none
    given: "" for all)."""
    if len(names) == 0:
        raise _not_written("no column is given")
    if len(types) != 0 and len(types) != len(names):
        raise _not_written(String(len(types)) + " types for " + String(len(names)) + " columns")
    var columns = List[_Written]()
    var head = "@relation " + _quoted(relation) + "\n\n"
    var samples = arrays[0].count()
    for k in range(len(names)):  # driver-loop: over the columns
        for j in range(k):  # small-loop(those before it)
            if names[j] == names[k]:
                raise _not_written("two columns have the name '" + names[k] + "'")
        if arrays[k].count() != samples:
            raise _not_written("the column '" + names[k] + "' has " + String(arrays[k].count()) + " values, and '" + names[0] + "' "
                               + String(samples))
        columns.append(_written(names[k], arrays[k], types[k] if len(types) > 0 else String()))
        head += "@attribute " + _quoted(names[k]) + " " + columns[k].kind_text + "\n"
    var parts = (samples + _WRITTEN - 1) // _WRITTEN
    var texts = List[String](length=parts + 1, fill=String())
    texts[0] = head + "\n@data\n"

    def one(t: Int) {mut texts, imm columns, imm samples}:
        var text = String()
        for i in range(t * _WRITTEN, min((t + 1) * _WRITTEN, samples)):  # this part's samples
            for c in range(len(columns)):  # small-loop(the columns)
                if c > 0:
                    text += ","
                ref column = columns[c]
                if column.worded:
                    text += _quoted(column.texts[i]) if column.texts[i] != "?" else String("?")
                    continue
                var x = bitcast[DType.float64](column.words[i])
                text += String("?") if not column.numbers.integer and x != x else column.numbers.text(column.words[i])
            text += "\n"
        texts[t + 1] = text^

    host_items(one, parts, 64 * samples * len(columns))
    return io_joined(texts)
