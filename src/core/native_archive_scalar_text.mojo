# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native scalar spelling for the existing archive metadata coercion contract.

Normal saved metadata is Unicode. Historical archives can also carry numeric
or byte fields; their standard scalar spelling is retained without constructing
Python/NumPy scalar objects. This is formatting only, never model arithmetic.
"""
from core.float_text import numpy_scalar_text  # the digits: exact, the same on every machine
from std.memory import bitcast
from core.native_archive_span import ArchiveSpan
from core.sequence_array_format import numpy_legacy_text, sequence_float_text


def archive_data_word(raw: ArchiveSpan, at: Int, width: Int) raises -> UInt64:
    var value = UInt64(0)
    var bytes = raw.slice(at, width)
    for i in range(width):
        value |= UInt64(bytes.byte(i)) << UInt64(8 * i)
    return value


def archive_bytes_repr(raw: ArchiveSpan) raises -> String:
    var single = False
    var double = False
    for i in range(raw.size):
        single = single or raw.byte(i) == 39
        double = double or raw.byte(i) == 34
    var quote = 34 if single and not double else 39
    var result = "b" + chr(quote)
    var digits = String("0123456789abcdef")
    var hex_bytes = digits.as_bytes()
    for i in range(raw.size):
        var byte = raw.byte(i)
        if byte == quote or byte == 92:
            result += "\\" + chr(byte)
        elif byte == 9:
            result += "\\t"
        elif byte == 10:
            result += "\\n"
        elif byte == 13:
            result += "\\r"
        elif byte >= 32 and byte < 127:
            result += chr(byte)
        else:
            result += "\\x" + chr(Int(hex_bytes[byte >> 4])) + chr(Int(hex_bytes[byte & 15]))
    return result + chr(quote)


def archive_float_text(bits: UInt64, width: Int, print_mode: Int) raises -> String:
    if width == 4:
        return sequence_float_text(UInt32(bits), print_mode)
    var half = width == 2
    var value = Float64(bitcast[DType.float16](UInt16(bits))) if half else bitcast[DType.float64](bits)
    if print_mode <= 113 and value - value == 0.0:
        # NumPy's half legacy path delegates to float formatting (six digits),
        # while binary64 uses DOUBLEPREC_STR=12; HALFPREC_STR is not that path.
        return numpy_legacy_text(value, 6 if half else 12)
    # NumPy2.3 chooses 1e3 for half; earlier/legacy<=2.2 and binary64
    # retain 1e16. Match the unrounded scalar's notation decision.
    return numpy_scalar_text(value, width, Float64(1e3) if half and print_mode > 202 else Float64(1e16))


def archive_scalar_text(raw: ArchiveSpan, dtype: String, print_mode: Int) raises -> String:
    if dtype == "<f2" or dtype == "<f4" or dtype == "<f8":
        var width = 2 if dtype == "<f2" else (4 if dtype == "<f4" else 8)
        return archive_float_text(archive_data_word(raw, 0, width), width, print_mode)
    if dtype == "<i8":
        return String(bitcast[DType.int64](archive_data_word(raw, 0, 8)))
    if dtype == "<i4":
        return String(bitcast[DType.int32](UInt32(archive_data_word(raw, 0, 4))))
    if dtype == "<u4":
        return String(UInt32(archive_data_word(raw, 0, 4)))
    return String(raw.byte(0))
