# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ARFF FILES (scipy.io.arff.loadarff), by the format's public description (Weka's Attribute-Relation File Format).

THE FILE. Lines that start with % are comments. `@relation <name>`, an `@attribute <name> <type>` a column, `@data`, then a line a
sample, its values with commas between them (or blanks, in a line without a comma). A name or a value with blanks stands in quotes.
A type is numeric (real, integer), string, or nominal: its values in braces. ? is a missing value: NaN in a numeric column, '?' in
the others.

THE ANSWER. `data` maps a column's name to its values, float64 or texts; `meta` has the relation's name, the columns' names and types
(numeric, nominal, string) and the values of each nominal one. SciPy's one record array holds what `data` does. String columns are
read, which SciPy refuses; dates, relational columns and sparse rows ({index value, ..}) are refused.

The samples are cut into parts at line ends, a task a part over the host's cores. No state."""
from std.math import nan
from core.host_column import host_items
from core.result_keys import answer_text_key
from core.result_words import result_words
from formats.io_words import IoAnswer, io_blank, io_cuts, io_line_end, io_text
from formats.svmlight import svm_number

comptime ARFF_NUMERIC = 0
comptime ARFF_NOMINAL = 1
comptime ARFF_STRING = 2


def _refused(text: String) -> Error:
    return Error("ValueError: mojolearn.io.arff.loadarff: " + text)


struct _Column(Copyable, Movable):
    var name: String
    var kind: Int
    #: a nominal column's values, in the file's order
    var values: List[String]

    def __init__(out self, var name: String, kind: Int, var values: List[String]):
        self.name = name^
        self.kind = kind
        self.values = values^


def _word(data: List[UInt8], mut at: Int, stop: Int, comma: Bool) raises -> String:
    """The value at `at`, which moves past it and its delimiter (a comma, or blanks): in quotes with a backslash before what
    stands for itself, or up to the delimiter."""
    while at < stop and io_blank(data[at]):  # small-loop(the blanks)
        at += 1
    if at >= stop:
        return String()
    var quote = data[at]
    if quote == UInt8(34) or quote == UInt8(39):
        at += 1
        var bytes = List[UInt8]()
        while at < stop and data[at] != quote:  # small-loop(a value's bytes)
            if data[at] == UInt8(92) and at + 1 < stop:
                at += 1
            bytes.append(data[at])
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


struct _Head(Movable):
    """The relation's name, the columns, and where the samples begin."""
    var relation: String
    var columns: List[_Column]
    var body: Int

    def __init__(out self, data: List[UInt8]) raises:
        self.relation = String()
        self.columns = List[_Column]()
        self.body = -1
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
                    self.columns.append(_column(data, i, end))
                elif word == "@data":
                    self.body = next
                else:
                    raise _refused("the header's word '" + word + "' is not @relation, @attribute or @data")
            elif i < end and data[i] != UInt8(37):
                raise _refused("the header has a line that is no comment and starts with no @")
            at = next
        if self.body < 0:
            raise _refused("the file has no @data")
        if len(self.columns) == 0:
            raise _refused("the file has no @attribute")
        for k in range(len(self.columns)):  # small-loop(the columns)
            for j in range(k):  # small-loop(those before it)
                if self.columns[j].name == self.columns[k].name:
                    raise _refused("two columns have the name '" + self.columns[k].name + "'")


def _column(data: List[UInt8], start: Int, stop: Int) raises -> _Column:
    """The column an @attribute line states."""
    var at = start
    var name = _word(data, at, stop, False)
    while at < stop and io_blank(data[at]):  # small-loop(the blanks)
        at += 1
    if at >= stop:
        raise _refused("the column '" + name + "' has no type")
    if data[at] == UInt8(123):  # {
        return _Column(name^, ARFF_NOMINAL, _nominal(data, at, stop))
    var kind = _word(data, at, stop, False).lower()
    if kind == "numeric" or kind == "real" or kind == "integer":
        return _Column(name^, ARFF_NUMERIC, List[String]())
    if kind == "string":
        return _Column(name^, ARFF_STRING, List[String]())
    if kind == "date" or kind == "relational":
        raise Error("NotImplementedError: mojolearn.io.arff.loadarff: the " + kind + " column '" + name + "' is not read; stated as "
                    + "string in the file's header, its values come as texts")
    raise _refused("the type '" + kind + "' of the column '" + name + "' is not known")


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
    var quote = UInt8(0)
    for i in range(start, stop):  # small-loop(a line's bytes)
        if quote != UInt8(0):
            if data[i] == quote:
                quote = UInt8(0)
        elif data[i] == UInt8(34) or data[i] == UInt8(39):
            quote = data[i]
        elif data[i] == UInt8(44):
            return True
    return False


def _holds(values: List[String], word: String) -> Bool:
    for k in range(len(values)):  # small-loop(a nominal column's values)
        if values[k] == word:
            return True
    return False


def _read_part(data: List[UInt8], start: Int, stop: Int, head: _Head) raises -> _Part:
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
        for c in range(len(head.columns)):  # small-loop(the columns)
            if i >= end and not (comma and c == len(head.columns) - 1):
                raise _refused("a sample has " + String(c) + " values, not " + String(len(head.columns)))
            var word = _word(data, i, end, comma)
            ref column = head.columns[c]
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
            part.texts.append(word^)
        while i < end and io_blank(data[i]):  # small-loop(the blanks)
            i += 1
        if i < end:
            raise _refused("a sample has more than " + String(len(head.columns)) + " values")
        part.samples += 1
    return part^


def arff_read(mut answer: IoAnswer, data: List[UInt8]) raises:
    """loadarff: `data` and `meta`."""
    var head = _Head(data)
    var stop = len(data)
    var cuts = io_cuts(data, head.body, stop)
    var count = len(cuts) - 1
    var parts = List[_Part](length=count, fill=_Part())

    def one(t: Int) {mut parts, imm data, imm cuts, imm head}:
        try:
            parts[t] = _read_part(data, cuts[t], cuts[t + 1], head)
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
    var numeric = 0
    var worded = 0
    for c in range(len(head.columns)):  # small-loop(the columns)
        numeric += 1 if head.columns[c].kind == ARFF_NUMERIC else 0
        worded += 1 if head.columns[c].kind != ARFF_NUMERIC else 0
    var number_at = 0
    var text_at = 0
    for c in range(len(head.columns)):  # driver-loop: over the columns (a field each)
        var name = "data." + answer_text_key(head.columns[c].name)
        if head.columns[c].kind == ARFF_NUMERIC:
            var values = List[Float64](length=samples, fill=0.0)

            def fill(t: Int) {mut values, imm parts, imm firsts, imm numeric, imm number_at}:
                for i in range(parts[t].samples):  # this part's samples
                    values[firsts[t] + i] = parts[t].numbers[i * numeric + number_at]

            host_items(fill, count, samples)
            answer.put(result_words(name^, values))
            number_at += 1
            continue
        var texts = List[String](length=samples, fill=String())

        def fill_texts(t: Int) {mut texts, imm parts, imm firsts, imm worded, imm text_at}:
            for i in range(parts[t].samples):  # this part's samples
                texts[firsts[t] + i] = parts[t].texts[i * worded + text_at]

        host_items(fill_texts, count, 16 * samples)
        answer.texts(name, texts)
        text_at += 1
    _meta(answer, head)


def _meta(mut answer: IoAnswer, head: _Head):
    """The fields of `meta`."""
    answer.text("meta.name", head.relation)
    var names = List[String]()
    var types = List[String]()
    var nominal = 0
    for c in range(len(head.columns)):  # small-loop(the columns)
        names.append(head.columns[c].name)
        var kind = head.columns[c].kind
        types.append(String("numeric") if kind == ARFF_NUMERIC else (String("nominal") if kind == ARFF_NOMINAL else String("string")))
        if kind == ARFF_NOMINAL:
            answer.texts("meta.values." + answer_text_key(head.columns[c].name), head.columns[c].values)
            nominal += 1
    if nominal == 0:
        answer.nesting.as_empty_mapping("meta.values")
    answer.texts("meta.names", names)
    answer.texts("meta.types", types)
