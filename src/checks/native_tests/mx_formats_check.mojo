# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BLOCK-SCALED FP8 AND FP4 CONVERSIONS against their definition (lane w946, 2026-12-26). gemm/mx_cells.mojo works on
the words of a float32 with integers; here every answer is worked out again in float64 from the formulas of the OCP
Microscaling Formats (MX) Specification, version 1.0, with none of its code:

  every code at every scale        the value (-1)^S 2^(E - bias) (1 + M / 2^m) 2^(s - 127) of 5.3 and 5.4
  blocks of arbitrary words        the scale by a search over the powers of two, the element by a search over every finite
                                   element for the nearest, ties to the even code (6.3)
  every code there and back        a block that holds the largest element packs to the codes and the scale it came from
  the split                        rows converted together and one at a time give the same bytes

A few hundred thousand scalar steps in all: no file, no device."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from gemm.host.mx_host import mx_pack_native, mx_unpack_native
from gemm.mx_cells import (
    MX_BLOCK, MX_E2M1, MX_E4M3, MX_E5M2, mx_blocks, mx_code_bytes, mx_pack_value, mx_scale_byte, mx_unpack_value,
)

comptime _INF = UInt32(0x7F800000)
comptime _NAN = UInt32(0x7FC00000)


def _pow2(e: Int) -> Float64:
    """2^e, -1022 <= e <= 1023."""
    return bitcast[DType.float64](UInt64(e + 1023) << 52)


def _word_value(word: UInt32) -> Float64:
    """The magnitude of a finite float32 word, from its fields (IEEE 754 3.4): no float32 is loaded."""
    var field = Int((word >> 23) & 255)
    var fraction = Float64(Int(word & 0x7FFFFF))
    if field == 0:
        return fraction * _pow2(-149)
    return (fraction + 8388608.0) * _pow2(field - 150)


struct _Format(Copyable, Movable):
    """The table rows of one element format, written out from Tables 2 and 5."""
    var exponent_bits: Int
    var fraction_bits: Int
    var bias: Int
    var largest: Int
    var largest_power: Int
    var infinity: Int
    var nan: Int

    def __init__(out self, element: Int):
        self.exponent_bits = 4
        self.fraction_bits = 3
        self.bias = 7
        self.largest = 0x7E
        self.largest_power = 8
        self.infinity = -1
        self.nan = 0x7F
        if element == MX_E5M2:
            self.exponent_bits = 5
            self.fraction_bits = 2
            self.bias = 15
            self.largest = 0x7B
            self.largest_power = 15
            self.infinity = 0x7C
            self.nan = 0x7E
        elif element == MX_E2M1:
            self.exponent_bits = 2
            self.fraction_bits = 1
            self.bias = 1
            self.largest = 0x7
            self.largest_power = 2
            self.infinity = -1
            self.nan = -1

    def sign(self) -> Int:
        return 1 << (self.exponent_bits + self.fraction_bits)

    def value(self, magnitude: Int) -> Float64:
        """The value of a finite code without its sign bit."""
        var e = magnitude >> self.fraction_bits
        var m = Float64(magnitude & ((1 << self.fraction_bits) - 1)) * _pow2(-self.fraction_bits)
        if e == 0:
            return m * _pow2(1 - self.bias)
        return (1.0 + m) * _pow2(e - self.bias)


def _unpack_all[ELEMENT: Int]() raises:
    var f = _Format(ELEMENT)
    for code in range(2 * f.sign()):
        var magnitude = code & (f.sign() - 1)
        var negative = UInt32(0x80000000) if code >= f.sign() else UInt32(0)
        for scale in range(256):
            var got = mx_unpack_value[ELEMENT](UInt32(code), UInt32(scale))
            var label = "element " + String(ELEMENT) + " code " + String(code) + " scale " + String(scale)
            if scale == 255 or (magnitude > f.largest and magnitude != f.infinity):
                require(got == _NAN, label + ": the NaN")
                continue
            if magnitude == f.infinity:
                require(got == (negative | _INF), label + ": the infinity")
                continue
            var want = f.value(magnitude) * _pow2(scale - 127)
            if want >= _pow2(128):
                require(got == (negative | _INF), label + ": past float32")
                continue
            require((got & UInt32(0x80000000)) == negative, label + ": the sign")
            require((got & UInt32(0x7FFFFFFF)) < _INF and _word_value(got) == want, label + ": the value")


def test_every_code_at_every_scale() raises:
    _unpack_all[MX_E4M3]()
    _unpack_all[MX_E5M2]()
    _unpack_all[MX_E2M1]()


def _words(count: Int, spread: Int) -> List[UInt32]:
    """`count` float32 words of a fixed sequence. `spread` 0: any words, NaN, infinities and subnormals among them; else
    each block's exponents lie within `spread` of one another, so its elements are neither all 0 nor all the largest, and
    every other word has few fraction bits, so ties happen."""
    var words = List[UInt32](capacity=count)
    var state = UInt32(20261226)
    var base = 0
    for i in range(count):
        state = state * 1664525 + 1013904223
        var word = state ^ (state >> 13)
        if spread > 0:
            if i % MX_BLOCK == 0:
                base = Int((word >> 9) % 230)
            var fraction = word & 0x7FFFFF
            if (word >> 24) & 1 != 0:
                fraction = fraction & 0x780000
            word = (word & 0x80000000) | (UInt32(base + Int((word >> 25) % UInt32(spread))) << 23) | fraction
        words.append(word)
    return words^


def _at(words: List[UInt32]) -> Int:
    return Int(words.unsafe_ptr())


def _bytes_at(words: List[UInt8]) -> Int:
    return Int(words.unsafe_ptr())


def _code_at(codes: List[UInt8], element: Int, row: Int, col: Int, cols: Int) -> Int:
    if element == MX_E2M1:
        var pair = Int(codes[row * mx_code_bytes(element, cols) + col // 2])
        return (pair >> 4) if col % 2 != 0 else (pair & 15)
    return Int(codes[row * cols + col])


def _pack_blocks(element: Int, words: List[UInt32], rows: Int, cols: Int, saturate: Int = 1) raises:
    """`saturate` 0: Table 3's overflow method. The code after the largest one is searched too, with the value its fields
    would have: E4M3's NaN and E5M2's infinity stand there."""
    var f = _Format(element)
    var code_bytes = mx_code_bytes(element, cols)
    var codes = List[UInt8](length=rows * code_bytes, fill=UInt8(0xAA))
    var scales = List[UInt8](length=rows * mx_blocks(cols), fill=UInt8(0xAA))
    _ = mx_pack_native([_bytes_at(codes), _bytes_at(scales), _at(words)], [rows, cols, element, saturate])
    for row in range(rows):
        if element == MX_E2M1 and cols % 2 != 0:
            require(Int(codes[(row + 1) * code_bytes - 1]) < 16, "an odd row's last half byte is 0")
        for block in range(mx_blocks(cols)):
            var label = "element " + String(element) + " row " + String(row) + " block " + String(block)
            var first = block * MX_BLOCK
            var last = min(first + MX_BLOCK, cols)
            var largest = 0.0
            var has_nan = False
            for col in range(first, last):
                var magnitude = words[row * cols + col] & 0x7FFFFFFF
                if magnitude > _INF:
                    has_nan = True
                else:
                    largest = max(largest, _word_value(min(magnitude, UInt32(0x7F7FFFFF))))
            var scale = Int(scales[row * mx_blocks(cols) + block])
            if has_nan and f.nan < 0:
                require(scale == 255, label + ": the NaN scale")
                for col in range(first, last):
                    require(_code_at(codes, element, row, col, cols) == 0, label + ": a NaN block's codes")
                continue
            var power = 127
            while power > -150 and _pow2(power) > largest:  # small-loop: the largest power of two not above it
                power -= 1
            require(scale == max(power - f.largest_power, -127) + 127, label + ": the scale " + String(scale))
            for col in range(first, last):
                var word = words[row * cols + col]
                var magnitude = word & 0x7FFFFFFF
                var got = _code_at(codes, element, row, col, cols)
                var place = label + " column " + String(col) + " code " + String(got)
                if magnitude > _INF:
                    require(got == f.nan, place + ": the NaN")
                    continue
                var x = _word_value(min(magnitude, UInt32(0x7F7FFFFF))) * _pow2(127 - scale)
                var nearest = 0
                var distance = x
                for code in range(1, f.largest + 2 - saturate):  # small-loop: every finite element
                    var away = abs(x - f.value(code))
                    if away < distance or (away == distance and code % 2 == 0):
                        nearest = code
                        distance = away
                if (word >> 31) != 0:
                    nearest += f.sign()
                require(got == nearest, place + ": the nearest element is " + String(nearest))
    _ = len(words)
    _ = len(codes)
    _ = len(scales)


def test_blocks_against_a_search() raises:
    var anything = _words(3 * 77, 0)
    anything[40] = UInt32(0xFFC00001)  # a NaN in a full block, one in a short block, and an infinity alone
    anything[77 + 70] = UInt32(0x7F800001)
    anything[2 * 77 + 76] = UInt32(0xFF800000)
    var close = _words(8 * 99, 12)
    for element in [MX_E4M3, MX_E5M2]:  # small-loop: the formats with an overflow method
        _pack_blocks(element, anything, 3, 77, 0)
        _pack_blocks(element, close, 8, 99, 0)
    for element in [MX_E4M3, MX_E5M2, MX_E2M1]:  # small-loop: the three formats
        _pack_blocks(element, anything, 3, 77)
        _pack_blocks(element, close, 8, 99)
        _pack_blocks(element, close, 99, 8)
        _pack_blocks(element, close, 792, 1)


def _there_and_back[ELEMENT: Int]() raises:
    var f = _Format(ELEMENT)
    # past the last scale here the largest element's product is no float32
    for scale in range(255 - f.largest_power):
        var top = mx_unpack_value[ELEMENT](UInt32(f.largest), UInt32(scale))
        require(Int(mx_scale_byte[ELEMENT](top)) == scale, "element " + String(ELEMENT) + ": the scale " + String(scale))
        for code in range(2 * f.sign()):
            if (code & (f.sign() - 1)) > f.largest:
                continue
            var back = mx_pack_value[ELEMENT](mx_unpack_value[ELEMENT](UInt32(code), UInt32(scale)), UInt32(scale),
                                              UInt32(f.largest))
            require(Int(back) == code, "element " + String(ELEMENT) + " code " + String(code) + " scale " + String(scale)
                    + " came back as " + String(Int(back)))


def test_every_code_there_and_back() raises:
    _there_and_back[MX_E4M3]()
    _there_and_back[MX_E5M2]()
    _there_and_back[MX_E2M1]()


def test_the_split_moves_no_byte() raises:
    """Enough elements that the call is split over the cores, against its rows one at a time, which are not."""
    var rows = 128
    var cols = 1001
    var words = _words(rows * cols, 12)
    for element in [MX_E4M3, MX_E5M2, MX_E2M1]:  # small-loop: the three formats
        var width = mx_code_bytes(element, cols)
        var across = mx_blocks(cols)
        var codes = List[UInt8](length=rows * width, fill=UInt8(0))
        var scales = List[UInt8](length=rows * across, fill=UInt8(0))
        var values = List[UInt32](length=rows * cols, fill=UInt32(0))
        _ = mx_pack_native([_bytes_at(codes), _bytes_at(scales), _at(words)], [rows, cols, element, 1])
        _ = mx_unpack_native([_at(values), _bytes_at(codes), _bytes_at(scales)], [rows, cols, element])
        var row_codes = List[UInt8](length=width, fill=UInt8(0))
        var row_scales = List[UInt8](length=across, fill=UInt8(0))
        var row_values = List[UInt32](length=cols, fill=UInt32(0))
        for row in range(rows):
            _ = mx_pack_native([_bytes_at(row_codes), _bytes_at(row_scales), _at(words) + 4 * row * cols],
                               [1, cols, element, 1])
            _ = mx_unpack_native([_at(row_values), _bytes_at(row_codes), _bytes_at(row_scales)], [1, cols, element])
            var same = True
            for i in range(width):
                same = same and codes[row * width + i] == row_codes[i]
            for i in range(across):
                same = same and scales[row * across + i] == row_scales[i]
            for i in range(cols):
                same = same and values[row * cols + i] == row_values[i]
            require(same, "element " + String(element) + " row " + String(row) + ": the split moved a byte")
        _ = len(codes)  # written and read through their addresses above
        _ = len(scales)
        _ = len(values)
        _ = len(row_codes)
        _ = len(row_scales)
        _ = len(row_values)
    _ = len(words)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
