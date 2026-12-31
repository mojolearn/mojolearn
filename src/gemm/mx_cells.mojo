# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BLOCK-SCALED FP8 AND FP4: the one body of the conversion (lane w946, 2026-12-26). The host column
(gemm/host/mx_host.mojo) and the device kernels (gemm/mx_device.mojo) inline these functions, and every step is integer
arithmetic on the words of a float32, so their bits agree by construction. A leaf: it imports the bit count and the
formats' words (gemm/mx_words.mojo) and nothing else.

  element     code (sign, exponent, fraction bits)   exponent bias   largest finite   holds
  MX_E4M3     1, 4, 3                                7               448  (0x7E)      a NaN (0x7F), no infinity
  MX_E5M2     1, 5, 2                                15              57344 (0x7B)     NaNs and infinities
  MX_E2M1     1, 2, 1                                1               6    (0x7)       neither
  MX_F16      1, 5, 10                               15              65504 (0x7BFF)   NaNs and infinities

MX_F16 IS IEEE 754 binary16 (lane w970, 2026-12-27), an element of the SAME two bodies (`mx_pack_value`,
`mx_unpack_value`) and of no block conversion: the block-scaled requests refuse it (`mx_request_check`), and it is read
only with one scale a tensor (gemm/operand_cells.mojo). Its codes are 16 bits (the sign in bit 15), its NaN 0x7E00, the code
after its largest finite one its infinity 0x7C00 (IEEE's overflow, `mx_limit` with saturate False). Its scale byte is
2 .. 254: the least element is 2^-24, and 2^-24 * 2^(s - 127) is a float32 from s = 2 on (2^-149), so its unpack is exact
as the others' is; a tensor's rule never gives it less than 2 (`mx_least_scale_byte`; gemm/operand_cells.mojo
`operand_scale`) and a request refuses a lesser one.

THE LAYOUT. The rows of a tensor are its last axis. Each row is cut into blocks of 32 elements from its start; the last
block of a row holds what is left, and nothing stands in for elements it does not have. A row has one scale byte a block. An
8-bit element is one code byte; 4-bit elements are two a byte, the first in the low four bits, and a row of odd length
leaves the high four bits of its last byte 0. Rows start on a byte, so a block of either width is written by one thread.

THE SCALE. Scale byte s is 2^(s - 127), s = 0 .. 254; 255 is NaN. Packing takes the largest power of two not above the
block's largest magnitude, divided by the largest power of two of the element format (2^8, 2^15, 2^2), and never below
2^-127 (a block of zeros has scale byte 0). An infinity counts as float32's largest finite value; a NaN counts as nothing.

THE ELEMENT. x / scale rounded to nearest, ties to even, subnormal elements kept. A magnitude past the largest finite
element after rounding (an infinity among them) is, with its sign, that element (saturate, 6.3's rule and the default) or
the code after it (`mx_limit`: the overflow method of Table 3, E4M3's NaN and E5M2's infinity; E2M1 has no such code and
only saturates). The scale is the same either way. A NaN is the element's NaN; E2M1 has none, so a NaN there makes the
block's scale NaN and its codes 0: the whole block unpacks to NaN.

UNPACKING is element times scale. Every finite product is a float32 exactly (at most four significant bits, none below
2^-143), except one of 2^128 or more, which packing never writes: it is the infinity of its sign, IEEE 754's overflow. A
NaN scale makes every element NaN, an element's NaN or infinity stays one, and the NaN is always 0x7FC00000."""
# PROVENANCE: "OCP Microscaling Formats (MX) Specification", Version 1.0 (Open Compute Project, September 2023),
# https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf, read 2026-12-26: 5.1 (the value
# of a block; a product past float32's range is implementation-defined), 5.2 Table 1 (the formats, k = 32), 5.3.1 Tables 2
# and 3 (E4M3, E5M2; an implementation must support both the saturate and the overflow method), 5.3.3 Table 5 (E2M1;
# saturation required, NaN inputs implementation-defined), 5.4.1 Table 7 (E8M0), 6.3 (the scale and the rounding of a
# conversion, which clamps). MX_F16 (lane w970): IEEE Std 754-2019, 3.4 and Table 3.5 (binary16: 5 exponent bits, bias 15,
# 10 fraction bits) and 4.3.1 (roundTiesToEven), 7.4 (overflow to the infinity); ~/mojolearn-evidence/w970/PROVENANCE.md.
# LEFT OPEN BY THE TEXT, and this file's choice: the scale of a block that holds an infinity, a
# NaN or only zeros (section 4 puts the scale's algorithm out of scope), a scale below 2^-127 (Table 7 has none), a short
# last block, and the order of 4-bit elements in a byte (5.1: the layout is not prescribed). binary32's fields: IEEE Std
# 754-2019, 3.4. Nothing else was read for this.
from std.bit import count_leading_zeros
# the formats, the block and a row's bytes: a leaf of their own (audit w965a), read from here as before
from gemm.mx_words import MX_BLOCK, MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, MX_MAX_COUNT, mx_blocks, mx_code_bytes

comptime _MAGNITUDE = UInt32(0x7FFFFFFF)
comptime _INFINITY = UInt32(0x7F800000)
comptime _LARGEST = UInt32(0x7F7FFFFF)
comptime _NAN = UInt32(0x7FC00000)
comptime _SCALE_NAN = UInt32(255)


@always_inline
def mx_fraction_bits(element: Int) -> Int:
    return 3 if element == MX_E4M3 else (2 if element == MX_E5M2 else (10 if element == MX_F16 else 1))


@always_inline
def mx_bias(element: Int) -> Int:
    return 7 if element == MX_E4M3 else (15 if element == MX_E5M2 or element == MX_F16 else 1)


@always_inline
def mx_top_exponent(element: Int) -> Int:
    """The exponent of the largest power of two the element holds."""
    return 8 if element == MX_E4M3 else (15 if element == MX_E5M2 or element == MX_F16 else 2)


@always_inline
def mx_top_code(element: Int) -> Int:
    """The code of the largest finite element."""
    return 0x7E if element == MX_E4M3 else (0x7B if element == MX_E5M2 else (0x7BFF if element == MX_F16 else 0x7))


@always_inline
def mx_least_scale_byte(element: Int) -> Int:
    """The least scale byte of the element's codes: 0 (2^-127), and 2 (2^-125) for MX_F16, below which its least element
    times the scale is no float32 (module note). A tensor's rule takes the larger of this and `mx_scale_byte`
    (gemm/operand_cells.mojo `operand_scale`), and a request refuses a lesser one."""
    return 2 if element == MX_F16 else 0


@always_inline
def mx_limit(element: Int, saturate: Bool) -> Int:
    """The largest code, without its sign, that packing writes for a number: the largest finite element, or the code after
    it, which is E4M3's NaN and E5M2's infinity (Table 3's overflow method)."""
    return mx_top_code(element) if saturate else mx_top_code(element) + 1


@always_inline
def mx_sign_shift(element: Int) -> Int:
    return 3 if element == MX_E2M1 else (15 if element == MX_F16 else 7)


def mx_extent_check(who: String, rows: Int, cols: Int, element: Int) raises:
    """A tensor's extents (a kernel counts in Int32) and its element format, once a tensor."""
    if rows <= 0 or cols <= 0 or rows > MX_MAX_COUNT // cols:
        raise Error(who + ": rows and cols must be positive and hold at most 2^30 elements, got " + String(rows)
                    + " x " + String(cols))
    if element < MX_E4M3 or element > MX_E2M1:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": unknown element " + String(element))


def mx_request_check(who: String, addresses: List[Int], params: List[Int], pack: Bool) raises:
    """The table entries' request, on both columns: three addresses, params (rows, cols, element) and, to pack, saturate
    (1, or 0 for the overflow method of an 8-bit element)."""
    if len(addresses) != 3 or len(params) != (4 if pack else 3):
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + " takes 3 addresses and the params rows, cols, element"
                    + (", saturate" if pack else ""))
    mx_extent_check(who, params[0], params[1], params[2])
    if pack and params[2] == MX_E2M1 and params[3] == 0:
        raise Error("RuntimeError: mojolearn fp8 entry: " + who + ": a 4-bit element has no code past its largest and only saturates")


@always_inline
def mx_scale_byte[ELEMENT: Int](largest: UInt32) -> UInt32:
    """The scale byte of a block whose largest finite magnitude has the float32 word `largest` (0: no such element)."""
    comptime TOP = mx_top_exponent(ELEMENT)
    # floor(log2) from the word: the exponent field, or a subnormal's highest bit (bit b is 2^(b - 149); 31 - 149 = -118).
    # `| 1` moves no highest bit and keeps the count off a zero word, whose answer is then clamped below
    var field = largest >> 23
    var exponent = Int32(field) - 127
    if field == 0:
        exponent = -118 - Int32(count_leading_zeros(largest | 1))
    return UInt32(max(exponent - Int32(TOP), Int32(-127)) + 127)


@always_inline
def mx_pack_value[ELEMENT: Int](word: UInt32, scale: UInt32, limit: UInt32) -> UInt32:
    """The code of the float32 `word` in a block of scale byte `scale` (0 .. 254); `limit`: `mx_limit`'s, once a call."""
    comptime FRACTION = mx_fraction_bits(ELEMENT)
    comptime LEAST = 1 - mx_bias(ELEMENT)
    comptime SIGN = mx_sign_shift(ELEMENT)
    var magnitude = word & _MAGNITUDE
    comptime if ELEMENT == MX_F16:
        if magnitude > _INFINITY:
            return UInt32(0x7E00)
    comptime if ELEMENT == MX_E4M3:
        if magnitude > _INFINITY:
            return UInt32(0x7F)
    comptime if ELEMENT == MX_E5M2:
        if magnitude > _INFINITY:
            return UInt32(0x7E)
    magnitude = min(magnitude, _LARGEST)
    var field = magnitude >> 23
    var significand = magnitude & UInt32(0x7FFFFF)
    if field != 0:
        significand = significand | UInt32(0x800000)
    # |x| / scale = significand * 2^unit
    var unit = Int32(max(field, UInt32(1))) - 150 - (Int32(scale) - 127)
    var exponent = 31 - Int32(count_leading_zeros(significand | 1)) + unit
    # the exponent the element is written with: its own, or the least one (a subnormal element)
    var written = max(exponent, Int32(LEAST))
    # the element's last place is 2^(written - FRACTION): the significand, three places up so that no shift is to the
    # left, loses `shift` bits; past 28 everything is below half a last place, as it is at 28. With h the significand's
    # highest bit, written - unit >= h, so shift >= h - FRACTION + 3: 0 .. 28, and `wide` < 2^27
    # (MX_F16, FRACTION 10: a normal float32 has h = 23, so shift >= 16; a subnormal one has unit = -22 - scale <= -24
    # from scale byte 2 on, and written >= -14, so shift >= -14 - 10 + 24 + 3 = 3: never a shift to the left)
    var shift = UInt32(min(written - Int32(FRACTION) - unit + 3, Int32(28)))
    var wide = significand << 3
    var kept = wide >> shift
    var one = UInt32(1) << shift
    var twice = (wide - (kept << shift)) << 1
    if twice > one or (twice == one and (kept & 1) != 0):  # nearest, ties to even
        kept += 1
    # `kept` carries the leading one of a normal element, and a carry into the next exponent, by itself
    var code = (UInt32(written - Int32(LEAST)) << UInt32(FRACTION)) + kept
    return ((word >> 31) << UInt32(SIGN)) | min(code, limit)


@always_inline
def mx_unpack_value[ELEMENT: Int](code: UInt32, scale: UInt32) -> UInt32:
    """The float32 word of the element `code` in a block of scale byte `scale`."""
    comptime FRACTION = mx_fraction_bits(ELEMENT)
    comptime BIAS = mx_bias(ELEMENT)
    comptime SIGN = mx_sign_shift(ELEMENT)
    comptime FIELDS = (1 << SIGN) - 1
    if scale == _SCALE_NAN:
        return _NAN
    var fields = code & UInt32(FIELDS)
    var sign = ((code >> UInt32(SIGN)) & 1) << 31
    comptime if ELEMENT == MX_E4M3:
        if fields == UInt32(0x7F):
            return _NAN
    comptime if ELEMENT == MX_E5M2:
        if fields == UInt32(0x7C):
            return sign | _INFINITY
        if fields > UInt32(0x7C):
            return _NAN
    comptime if ELEMENT == MX_F16:
        # (below, MX_F16's unit is 1 - 25 + scale - 127 >= -149 from scale byte 2 on, which its requests hold, so
        # unit + 149 is 0 .. 22 for it too)
        if fields == UInt32(0x7C00):
            return sign | _INFINITY
        if fields > UInt32(0x7C00):
            return _NAN
    var field = fields >> UInt32(FRACTION)
    var significand = fields & UInt32((1 << FRACTION) - 1)
    if field != 0:
        significand = significand | UInt32(1 << FRACTION)
    if significand == 0:
        return sign
    # element * scale = significand * 2^unit, unit >= -143
    var unit = Int32(max(field, UInt32(1))) - Int32(BIAS + FRACTION) + Int32(scale) - 127
    var highest = 31 - Int32(count_leading_zeros(significand))
    var exponent = unit + highest
    if exponent > 127:
        return sign | _INFINITY
    if exponent < -126:  # unit + 149 is 6 .. 22; below, 23 - highest is 20 .. 23
        return sign | (significand << UInt32(unit + 149))
    return sign | (UInt32(exponent + 127) << 23) | ((significand << UInt32(23 - highest)) & UInt32(0x7FFFFF))


@always_inline
def mx_pack_block[oc: MutOrigin, os: MutOrigin, ox: MutOrigin, //, ELEMENT: Int, TURNED: Bool = False](
    codes: MutPointer[UInt8, oc],
    scales: MutPointer[UInt8, os],
    x: MutPointer[UInt32, ox],
    row: Int,
    block: Int,
    cols: Int,
    limit: UInt32,
    rows: Int = 0,
):
    """Block `block` of row `row`: its scale byte and its codes (`limit`: `mx_limit`'s). TURNED: `x` holds the tensor with
    its rows and columns exchanged, `cols` rows of `rows` words, and row `row` is read down that column of it; `rows` is
    read there alone. (At compile time: without it the step is the constant 1.)"""
    var first = block * MX_BLOCK
    var width = min(MX_BLOCK, cols - first)
    var words = x.unsafe_offset(row * cols + first)
    var step = 1
    comptime if TURNED:
        words = x.unsafe_offset(first * rows + row)
        step = rows
    var largest = UInt32(0)
    var has_nan = False
    for i in range(width):
        var magnitude = words.unsafe_load(i * step) & _MAGNITUDE
        if magnitude > _INFINITY:
            has_nan = True
        else:
            largest = max(largest, min(magnitude, _LARGEST))
    var scale = mx_scale_byte[ELEMENT](largest)
    var scale_at = row * mx_blocks(cols) + block
    comptime if ELEMENT == MX_E2M1:
        var into = codes.unsafe_offset(row * mx_code_bytes(ELEMENT, cols) + first // 2)
        if has_nan:
            scales.unsafe_store(scale_at, UInt8(255))
            for i in range((width + 1) // 2):
                into.unsafe_store(i, UInt8(0))
            return
        scales.unsafe_store(scale_at, UInt8(scale))
        for i in range(width // 2):
            var low = mx_pack_value[ELEMENT](words.unsafe_load(2 * i * step), scale, limit)
            var high = mx_pack_value[ELEMENT](words.unsafe_load((2 * i + 1) * step), scale, limit)
            into.unsafe_store(i, UInt8(low | (high << 4)))
        if width % 2 != 0:
            into.unsafe_store(width // 2, UInt8(mx_pack_value[ELEMENT](words.unsafe_load((width - 1) * step), scale, limit)))
    else:
        var into = codes.unsafe_offset(row * cols + first)
        scales.unsafe_store(scale_at, UInt8(scale))
        for i in range(width):
            into.unsafe_store(i, UInt8(mx_pack_value[ELEMENT](words.unsafe_load(i * step), scale, limit)))


@always_inline
def mx_unpack_at[oc: MutOrigin, //, ELEMENT: Int](
    codes: MutPointer[UInt8, oc], start: Int, col: Int, scale: UInt32
) -> UInt32:
    """The float32 word of element `col` of the row whose codes start at byte `start`, in a block of scale byte `scale`."""
    comptime if ELEMENT == MX_E2M1:
        var pair = UInt32(codes.unsafe_load(start + col // 2))
        return mx_unpack_value[ELEMENT](pair >> UInt32(4 * (col % 2)), scale)
    else:
        return mx_unpack_value[ELEMENT](UInt32(codes.unsafe_load(start + col)), scale)
