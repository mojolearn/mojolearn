# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SVMLIGHT / LIBSVM TEXT FORMAT (lane w818, 2026-12-24): scikit-learn 1.9.1's reader and writer
(sklearn/datasets/_svmlight_format_io.py, _svmlight_format_fast.pyx) in the core, for `datasets.load_svmlight_file`,
`load_svmlight_files` and `dump_svmlight_file` (formats/svmlight_entry.mojo).

A line is `label [qid:n] index:value index:value ... # comment`, the indices ascending; with several labels a sample they
are joined by commas, and may be missing.

EXACT. A number is read as Python's float() reads it, the nearest binary64: a decimal of at most 15 digits scaled by at
most 10**22 is one exact float64 operation (Clinger's case, most of a data file), every other one goes to the library's
exact reader (core/member_schema_text.mojo). A number is written as '%.16g' (scikit-learn's), through the exact digits of
core/float_text.mojo. Nothing here depends on the machine.

PARALLEL. The bytes are cut at line ends into parts of at least `SVM_PART` bytes, one task a part over the host's cores;
the parts are joined in the file's order, and of several refusals the first in the file is raised. The writer cuts the
rows alike. A file is host bytes on every column: no device reads or writes it. No state."""
from std.memory import bitcast
from core.float_text import schema_float_e, schema_float_fixed
from core.host_parallel import host_parallelize
from core.member_schema_text import schema_parse_float, schema_parse_int

#: the least bytes (reader) and stored values (writer) of one task: a fixed number, so the parts never follow the cores
comptime SVM_PART = 1 << 20
comptime SVM_WRITE_PART = 1 << 14

comptime _HASH = UInt8(35)
comptime _LINE = UInt8(10)
comptime _COLON = UInt8(58)
comptime _COMMA = UInt8(44)


struct SvmPart(Copyable, Movable):
    """What one part of a file holds: a sample's stored values end at `ends[i]`, its labels at `label_ends[i]`."""
    var values: List[Float64]
    var indices: List[Int]
    var ends: List[Int]
    var labels: List[Float64]
    var label_ends: List[Int]
    var queries: List[Int64]
    var refusal: String

    def __init__(out self):
        self.values = List[Float64]()
        self.indices = List[Int]()
        self.ends = List[Int]()
        self.labels = List[Float64]()
        self.label_ends = List[Int]()
        self.queries = List[Int64]()
        self.refusal = String()

    def samples(self) -> Int:
        return len(self.ends)

    def join(mut self, more: SvmPart):
        """The part that follows this one in the file."""
        var values = len(self.values)
        var labels = len(self.labels)
        self.values.extend(more.values.copy())
        self.indices.extend(more.indices.copy())
        self.labels.extend(more.labels.copy())
        self.queries.extend(more.queries.copy())
        for i in range(len(more.ends)):  # driver-loop: over the part's samples (offsets)
            self.ends.append(values + more.ends[i])
            self.label_ends.append(labels + more.label_ends[i])


@always_inline
def _is_space(c: UInt8) -> Bool:
    """bytes.split()'s separators."""
    return c == UInt8(32) or (c >= UInt8(9) and c <= UInt8(13))


@always_inline
def _is_digit(c: UInt8) -> Bool:
    return c >= UInt8(48) and c <= UInt8(57)


def _text(data: List[UInt8], start: Int, stop: Int) -> String:
    var text = String()
    for i in range(start, stop):  # small-loop(one word's bytes)
        text += chr(Int(data[i]))
    return text


def _power(k: Int) -> Float64:
    """10**k, exact for 0 <= k <= 22."""
    var x = Float64(1)
    for _ in range(k):  # small-loop(at most 22: every step is exact)
        x *= 10.0
    return x


def svm_number(data: List[UInt8], start: Int, stop: Int) raises -> Float64:
    """float(data[start:stop])."""
    var i = start
    var negative = False
    if i < stop and (data[i] == UInt8(45) or data[i] == UInt8(43)):
        negative = data[i] == UInt8(45)
        i += 1
    var mantissa = 0
    var digits = 0
    var places = 0
    var point = False
    var seen = False
    while i < stop:  # small-loop(one number's characters)
        var c = data[i]
        if _is_digit(c):
            seen = True
            if mantissa > 0 or c != UInt8(48):
                digits += 1
            if digits > 15:
                break
            mantissa = 10 * mantissa + Int(c) - 48
            if point:
                places += 1
        elif c == UInt8(46) and not point:
            point = True
        else:
            break
        i += 1
    var exponent = 0
    if i < stop and digits <= 15 and seen and (data[i] == UInt8(101) or data[i] == UInt8(69)):
        var j = i + 1
        var down = False
        if j < stop and (data[j] == UInt8(45) or data[j] == UInt8(43)):
            down = data[j] == UInt8(45)
            j += 1
        var held = j < stop
        while j < stop and _is_digit(data[j]) and exponent < 1000:  # small-loop(the exponent's digits)
            exponent = 10 * exponent + Int(data[j]) - 48
            j += 1
        if held and j == stop:
            i = j
            exponent = -exponent if down else exponent
    var scale = exponent - places
    if i == stop and seen and digits <= 15 and scale >= -22 and scale <= 22:
        var x = Float64(mantissa)
        x = x * _power(scale) if scale >= 0 else x / _power(-scale)
        return -x if negative else x
    var word = _text(data, start, stop)
    var parsed = schema_parse_float(word)
    if not parsed.ok:
        raise Error("ValueError: could not convert string to float: b'" + word + "'")
    return parsed.number


def _whole(data: List[UInt8], start: Int, stop: Int) raises -> Int:
    """int(data[start:stop])."""
    var i = start
    var x = 0
    while i < stop and i - start < 18 and _is_digit(data[i]):  # small-loop(one index's digits)
        x = 10 * x + Int(data[i]) - 48
        i += 1
    if i == stop and stop > start:
        return x
    var word = _text(data, start, stop)
    var parsed = schema_parse_int(word)
    if not parsed.ok or parsed.overflow:
        raise Error("ValueError: invalid literal for int() with base 10: b'" + word + "'")
    return Int(parsed.integer)


def _find(data: List[UInt8], start: Int, stop: Int, c: UInt8) -> Int:
    """The first `c` of data[start:stop], or `stop`."""
    var i = start
    while i < stop and data[i] != c:  # small-loop(one word's bytes)
        i += 1
    return i


def _part(data: List[UInt8], start: Int, stop: Int, multilabel: Bool, zero_based: Bool, query_id: Bool) raises -> SvmPart:
    """The samples of the lines in data[start:stop]."""
    var part = SvmPart()
    var at = start
    while at < stop:  # native data loop (this part's lines)
        var line = _find(data, at, stop, _LINE)
        var end = _find(data, at, line, _HASH)
        var i = at
        at = line + 1
        var word = 0
        var previous = -1
        while True:  # native data loop (this line's words)
            while i < end and _is_space(data[i]):  # small-loop(the blanks between two words)
                i += 1
            if i >= end:
                break
            var stop_word = i
            while stop_word < end and not _is_space(data[stop_word]):  # small-loop(one word's bytes)
                stop_word += 1
            var colon = _find(data, i, stop_word, _COLON)
            if word == 0:
                word = 1
                if multilabel and colon < stop_word:
                    part.label_ends.append(len(part.labels))  # no label: the first word is a feature
                elif multilabel:
                    var first = len(part.labels)
                    var from_ = i
                    while from_ <= stop_word:  # small-loop(the sample's labels)
                        var comma = _find(data, from_, stop_word, _COMMA)
                        var label = svm_number(data, from_, comma)
                        part.labels.append(label)
                        var k = len(part.labels) - 1
                        while k > first and part.labels[k - 1] > label:  # small-loop(the label's place: they are sorted)
                            part.labels[k] = part.labels[k - 1]
                            k -= 1
                        part.labels[k] = label
                        from_ = comma + 1
                    part.label_ends.append(len(part.labels))
                    i = stop_word
                    continue
                else:
                    part.labels.append(svm_number(data, i, stop_word))
                    part.label_ends.append(len(part.labels))
                    i = stop_word
                    continue
            if colon == stop_word:
                raise Error("ValueError: not enough values to unpack (expected 2, got 1)")
            if word == 1 and colon - i >= 3 and data[i] == UInt8(113) and data[i + 1] == UInt8(105) and data[
                    i + 2] == UInt8(100):  # qid
                word = 2
                if query_id:
                    part.queries.append(Int64(_whole(data, colon + 1, stop_word)))
                i = stop_word
                continue
            word = 2
            var index = _whole(data, i, colon)
            if index < 0 or (index == 0 and not zero_based):
                raise Error("ValueError: Invalid index " + String(index) + " in SVMlight/LibSVM data file.")
            if index <= previous:
                raise Error("ValueError: Feature indices in SVMlight/LibSVM data file should be sorted and unique.")
            previous = index
            part.indices.append(index)
            part.values.append(svm_number(data, colon + 1, stop_word))
            i = stop_word
        if word > 0:
            part.ends.append(len(part.values))
    return part^


def svm_read(data: List[UInt8], multilabel: Bool, zero_based: Bool, query_id: Bool, offset: Int, length: Int) raises -> SvmPart:
    """The samples of a file's bytes: from the line after the one `offset` falls in, to the first line that ends past
    offset + length (0: the start; length <= 0: the end), so that calls over neighbouring segments share no line."""
    var start = 0
    var stop = len(data)
    if offset > 0:
        start = min(_find(data, min(offset, stop), stop, _LINE) + 1, stop)
    if length > 0 and offset + length < stop:
        stop = min(_find(data, max(offset + length, start), stop, _LINE) + 1, stop)
    # the parts, each from a line's start
    var cuts: List[Int] = [start]
    while cuts[len(cuts) - 1] < stop:  # driver-loop: over the parts
        var last = cuts[len(cuts) - 1]
        cuts.append(stop if stop - last <= SVM_PART else min(_find(data, last + SVM_PART, stop, _LINE) + 1, stop))
    var count = len(cuts) - 1
    var parts = List[SvmPart](length=max(count, 1), fill=SvmPart())

    def _read(t: Int) {imm data, imm cuts, mut parts, imm multilabel, imm zero_based, imm query_id}:
        try:
            parts[t] = _part(data, cuts[t], cuts[t + 1], multilabel, zero_based, query_id)
        except problem:
            parts[t].refusal = String(problem)

    host_parallelize(_read, count, stop - start)
    for t in range(count):  # driver-loop: over the parts
        if parts[t].refusal.byte_length() > 0:
            raise Error(parts[t].refusal)
    var whole = SvmPart()
    swap(whole, parts[0])
    for t in range(1, count):  # driver-loop: over the parts
        whole.join(parts[t])
    return whole^


# ---------------------------------------------------------------- the writer


def svm_g16(x: Float64) -> String:
    """'%.16g' % x: sixteen significant digits of the exact value, trailing zeros left out."""
    var whole = Int(x) if x > -1.0e15 and x < 1.0e15 else 0
    if Float64(whole) == x and (whole != 0 or bitcast[DType.uint64](x) == UInt64(0)):
        return String(whole)
    var whole_text = schema_float_e(x, 15)
    var size = whole_text.byte_length()
    var split = whole_text.find("e")
    if split < 0:
        return whole_text  # nan, inf
    var exponent = Int(schema_parse_int(String(whole_text[byte=split + 1:size])).integer)
    var tail = String()
    var text: String
    if exponent >= -4 and exponent < 16:
        text = schema_float_fixed(x, 15 - exponent)
    else:
        tail = String(whole_text[byte=split:size])
        text = String(whole_text[byte=0:split])
    if text.find(".") < 0:
        return text + tail
    var end = text.byte_length()
    var bytes = text.as_bytes()
    while bytes[end - 1] == UInt8(48):  # small-loop(the trailing zeros)
        end -= 1
    if bytes[end - 1] == UInt8(46):
        end -= 1
    return String(text[byte=0:end]) + tail
