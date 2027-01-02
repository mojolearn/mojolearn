# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TEXT OF NUMBERS IN A FILE, IN PARTS: the lines, words and cuts that the readers of formats/ take a text file by, and the texts a writer joins (moved here
from formats/io_words.mojo by lane S12, 2027-01-01, as they were, for a family that reads a text format of its own: fem/mesh_text.mojo). A leaf
(tools/ops/layering.json): it imports the floor alone. No state."""
from std.memory import bitcast
from core.float_text import numpy_scalar_text, schema_float_repr

#: the least bytes of one task of a reader: a fixed number, so the parts never follow the cores
comptime IO_PART = 1 << 20


@always_inline
def io_blank(c: UInt8) -> Bool:
    return c == UInt8(32) or (c >= UInt8(9) and c <= UInt8(13))


def io_line_end(data: List[UInt8], start: Int, stop: Int) -> Int:
    """The place of the line end at or after `start`, or `stop`."""
    var i = start
    while i < stop and data[i] != UInt8(10):  # small-loop(one line's bytes)
        i += 1
    return i


def io_text(data: List[UInt8], start: Int, stop: Int) raises -> String:
    """data[start:stop] as a text; bytes that are no UTF-8 are read as Latin-1."""
    var plain = True
    var bytes = List[UInt8](capacity=max(stop - start, 1))
    for i in range(start, stop):  # small-loop(a word, a name or a line)
        plain = plain and data[i] < UInt8(128)
        bytes.append(data[i])
    if plain:
        return String(from_utf8=bytes)
    try:
        return String(from_utf8=bytes)
    except:
        var text = String()
        for i in range(len(bytes)):  # small-loop(the same bytes)
            text += chr(Int(bytes[i]))
        return text^


def io_words_of(data: List[UInt8], start: Int, stop: Int) raises -> List[String]:
    """The words of data[start:stop], cut at blanks: a header's line."""
    var words = List[String]()
    var i = start
    while i < stop:  # small-loop(one line's bytes)
        while i < stop and io_blank(data[i]):  # small-loop(the blanks)
            i += 1
        var first = i
        while i < stop and not io_blank(data[i]):  # small-loop(a word)
            i += 1
        if i > first:
            words.append(io_text(data, first, i))
    return words^


def io_cuts(data: List[UInt8], start: Int, stop: Int) -> List[Int]:
    """The parts of data[start:stop], each from a line's start and of at least IO_PART bytes but the last."""
    var cuts: List[Int] = [start]
    while cuts[len(cuts) - 1] < stop:  # driver-loop: over the parts
        var last = cuts[len(cuts) - 1]
        cuts.append(stop if stop - last <= IO_PART else min(io_line_end(data, last + IO_PART, stop) + 1, stop))
    return cuts^


def io_number_text(x: Float64) -> String:
    """The shortest digits that read back as x, a whole number without a point."""
    if x > -1.0e15 and x < 1.0e15:
        var whole = Int(x)
        if Float64(whole) == x and (whole != 0 or bitcast[DType.uint64](x) == UInt64(0)):
            return String(whole)
    return schema_float_repr(x)


def io_single_text(x: Float64) -> String:
    """The same of a float32: the shortest digits that read back as it."""
    if x != Float64(Int(x) if x > -1.0e7 and x < 1.0e7 else 0):
        return numpy_scalar_text(x, 4, 1.0e16)
    return io_number_text(x)


def io_joined(texts: List[String]) -> List[UInt8]:
    """The texts one after another."""
    var total = 0
    for k in range(len(texts)):  # small-loop(one text a part of the file)
        total += texts[k].byte_length()
    var data = List[UInt8](capacity=max(total, 1))
    for k in range(len(texts)):  # driver-loop: over the parts, in order
        data.extend(texts[k].as_bytes())
    return data^
