# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MATRIX PRODUCTS WITH FP8 OPERANDS on the host column (lane w950, 2026-12-26; gemm/operand_cells.mojo has the definition).

  the contract            product_fp8(A8, B8) == product_f32(decode(A8), decode(B8)) bit for bit, the float32 product being
                          the CPU library's own (gemm/host/linalg_native.mojo `gemm_native`), for the three operations, the
                          pairs of operand kinds, scales at both ends and shapes on both sides of the profile's leaf of
                          128 steps (core/gemm_contract_leaf.mojo:19 CONTRACT_K_LEAF_MIN): k of 1, 2, 127, 128, 129, 257
                          and 385 (one leaf; a short last leaf; three and four leaves of the fold), and 131201 (more
                          than 1024 leaves of 128: leaves of 129, the leaf rule's other arm)
  products by hand        2 x 2, 2 x 3 and 1 x 385 x 1 products worked out from the codes with none of the library's code:
                          the largest element, a subnormal element, both zeros, a NaN element, a NaN scale, and three
                          partial sums that only the fold's tree adds exactly
  the conversions         to_fp8's scale and codes against the block rule on the whole tensor (gemm/mx_cells.mojo, which its
                          own check holds to the specification), from_fp8 of every code at four scales, and both there and
                          back
  block-scaled rows       product_mx(A, B) == product_f32(from_mx(A), from_mx(B)^T) bit for bit (linalg.matmul_mxfp8 and
                          matmul_mxfp4), rows on both sides of a block of 32 and of the leaf of 128 steps, operands given
                          as numbers and as codes
  one scale, 16 and 4 bits   to_fp16 and to_fp4 against the cells' rule, a row of odd length, a NaN
  the strides             `operand_strides` against the four lines of the float32 contract's section 3, written out here
  the refusals            two float32 operands, a scale that is no byte, an unknown kind

A few hundred thousand scalar steps: no file, no device."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.operand_cells import FP8_F32, FP8_SCALE_ONE, operand_strides
from gemm.host.operand_host import (
    fp8_gemm_native, mx_rows_gemm_native, operand_pack_native as fp8_pack_native, operand_unpack_native as fp8_unpack_native,
)
from gemm.host.linalg_native import gemm_native
from gemm.host.mx_host import mx_pack_native, mx_unpack_native
from gemm.mx_cells import (
    MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, mx_blocks, mx_code_bytes, mx_limit, mx_pack_value, mx_scale_byte, mx_unpack_value,
)

comptime _NAN = UInt32(0x7FC00000)


def _next(mut state: UInt32) -> UInt32:
    state = state * 1664525 + 1013904223
    return state ^ (state >> 13)


def _is_nan(word: UInt32) -> Bool:
    return (word & 0x7FFFFFFF) > 0x7F800000


def _same_word(a: UInt32, b: UInt32) -> Bool:
    """Equal words, or two NaNs (the sign and payload of a NaN an addition makes are the processor's)."""
    return a == b or (_is_nan(a) and _is_nan(b))


def _codes(count: Int, mut state: UInt32) -> List[UInt8]:
    """Arbitrary code bytes: every element, the NaNs and E5M2's infinities among them."""
    var v = List[UInt8](length=max(count, 1), fill=UInt8(0))
    for i in range(count):
        v[i] = (_next(state) >> 9).cast[DType.uint8]()
    return v^


def _words(count: Int, mut state: UInt32) -> List[UInt32]:
    """Float32 words of moderate size, with a subnormal, a zero of each sign and a large one among them."""
    var v = List[UInt32](length=max(count, 1), fill=UInt32(0))
    for i in range(count):
        var word = _next(state)
        v[i] = (word & 0x807FFFFF) | ((120 + ((word >> 24) % 14)) << 23)
        if i % 11 == 5:
            v[i] = word & 0x807FFFFF  # a subnormal (or a zero)
        elif i % 13 == 7:
            v[i] = word & 0x80000000
    return v^


def _decoded(codes: List[UInt8], count: Int, kind: Int, scale: Int) raises -> List[UInt32]:
    """The float32 words of an FP8 operand: `from_fp8`'s."""
    var v = List[UInt32](length=max(count, 1), fill=UInt32(0))
    _ = fp8_unpack_native([Int(v.unsafe_ptr()), Int(codes.unsafe_ptr())], [count, kind, scale])
    return v^


def _contract(m: Int, n: Int, k: Int, op: Int, ka: Int, kb: Int, sa: Int, sb: Int, mut state: UInt32) raises:
    var label = ("m " + String(m) + " n " + String(n) + " k " + String(k) + " op " + String(op) + " kinds " + String(ka)
                 + " " + String(kb) + " scales " + String(sa) + " " + String(sb))
    var a_codes = _codes(m * k, state)
    var b_codes = _codes(n * k, state)
    var a_words = _words(m * k, state)
    var b_words = _words(n * k, state)
    # the float32 words are settled first: an address is taken only from storage that is not replaced after it
    if ka != FP8_F32:
        a_words = _decoded(a_codes, m * k, ka, sa)
    if kb != FP8_F32:
        b_words = _decoded(b_codes, n * k, kb, sb)
    var a_at = Int(a_codes.unsafe_ptr())
    var b_at = Int(b_codes.unsafe_ptr())
    if ka == FP8_F32:
        a_at = Int(a_words.unsafe_ptr())
    if kb == FP8_F32:
        b_at = Int(b_words.unsafe_ptr())
    var got = List[UInt32](length=m * n, fill=UInt32(1))
    var want = List[UInt32](length=m * n, fill=UInt32(2))
    var cells = fp8_gemm_native([Int(got.unsafe_ptr()), a_at, b_at], [m, n, k, op, ka, kb, sa, sb])
    require(cells == m * n, label + ": the cells returned")
    _ = gemm_native(Int(want.unsafe_ptr()), Int(a_words.unsafe_ptr()), Int(b_words.unsafe_ptr()), [m, n, k, op])
    for i in range(m * n):
        require(_same_word(got[i], want[i]), label + ": cell " + String(i) + " is " + String(got[i]) + ", the float32"
                + " product of the decoded operands " + String(want[i]))
    _ = len(a_codes)  # read through their addresses above
    _ = len(b_codes)
    _ = len(a_words)
    _ = len(b_words)


def test_product_is_the_float32_product_of_the_decoded_operands() raises:
    var state = UInt32(20261226)
    var ks: List[Int] = [1, 2, 127, 128, 129, 257, 385]
    var kinds: List[Int] = [MX_E4M3, MX_E4M3, MX_E4M3, MX_E5M2, MX_E5M2, FP8_F32, FP8_F32, MX_E4M3, MX_E5M2, MX_E5M2]
    var scales: List[Int] = [127, 127, 120, 131, 0, 254, 143, 111]
    var turn = 0
    for ki in range(len(ks)):
        for op in [OP_NN, OP_NT, OP_TN]:
            for pair in range(len(kinds) // 2):
                var m = 1 + (turn % 5)
                var n = 1 + ((turn // 2) % 7)
                var s = 2 * (turn % (len(scales) // 2))
                _contract(m, n, ks[ki], op, kinds[2 * pair], kinds[2 * pair + 1], scales[s], scales[s + 1], state)
                turn += 1
    # k = 131201: more than CONTRACT_MAX_LEAVES (1024) leaves of 128, so the leaf rule's other arm: a leaf of
    # ceil(k / 1024) = 129 steps, 1018 leaves, a ten-level tree with carries (core/gemm_contract_leaf.mojo
    # contract_leaf_size). About half a million steps.
    _contract(1, 2, 131201, OP_NN, MX_E4M3, MX_E5M2, 127, 120, state)
    _contract(2, 1, 131201, OP_TN, FP8_F32, MX_E4M3, 127, 131, state)


def _product(m: Int, n: Int, k: Int, op: Int, a: List[UInt8], ka: Int, sa: Int, b: List[UInt8], kb: Int,
             sb: Int) raises -> List[Float32]:
    var c = List[UInt32](length=m * n, fill=UInt32(0))
    _ = fp8_gemm_native([Int(c.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr())], [m, n, k, op, ka, kb, sa, sb])
    var values = List[Float32](length=m * n, fill=0.0)
    for i in range(m * n):
        values[i] = bitcast[DType.float32](c[i])
    return values^


def test_products_by_hand() raises:
    # E4M3 (Table 2 of the specification): a code is sign, four exponent bits, three fraction bits, the bias 7.
    # 0x38 = 1, 0x40 = 2, 0x44 = 3, 0xB8 = -1, 0x30 = 0.5, 0x48 = 4, 0x3C = 1.5
    var a: List[UInt8] = [0x38, 0x40, 0x44, 0xB8]  # [[1, 2], [3, -1]]
    var b: List[UInt8] = [0x30, 0x38, 0x48, 0x3C]  # [[0.5, 1], [4, 1.5]]
    var c = _product(2, 2, 2, OP_NN, a, MX_E4M3, 127, b, MX_E4M3, 127)
    require(c[0] == 8.5 and c[1] == 4.0 and c[2] == -2.5 and c[3] == 1.5, "[[1, 2], [3, -1]] @ [[0.5, 1], [4, 1.5]]")
    # the same product with a stored as its transpose, then with b stored as its transpose
    var at: List[UInt8] = [0x38, 0x44, 0x40, 0xB8]
    var bt: List[UInt8] = [0x30, 0x48, 0x38, 0x3C]
    c = _product(2, 2, 2, OP_TN, at, MX_E4M3, 127, b, MX_E4M3, 127)
    require(c[0] == 8.5 and c[1] == 4.0 and c[2] == -2.5 and c[3] == 1.5, "a stored as its transpose")
    c = _product(2, 2, 2, OP_NT, a, MX_E4M3, 127, bt, MX_E4M3, 127)
    require(c[0] == 8.5 and c[1] == 4.0 and c[2] == -2.5 and c[3] == 1.5, "b stored as its transpose")
    # 2 x 3 at the scale 2 (byte 128): 0x7E the largest element 448, 0x01 the smallest subnormal one 2^-9, 0x80 -0;
    # times E5M2 (bias 15, two fraction bits) 0x3C = 1, 0x40 = 2, 0x7B = 1.75 * 2^15 = 57344:
    # 896 * 1 + 2^-8 * 2 + 0 = 896.0078125, and 2 * 1 + (-0) * 2 + (-2) * 57344 = -114686
    var wide: List[UInt8] = [0x7E, 0x01, 0x00, 0x38, 0x80, 0xB8]
    var column: List[UInt8] = [0x3C, 0x40, 0x7B]
    c = _product(2, 1, 3, OP_NN, wide, MX_E4M3, 128, column, MX_E5M2, 127)
    require(c[0] == 896.0078125 and c[1] == -114686.0, "the largest and a subnormal element at the scale 2")
    # a NaN element makes its cell NaN; a row of both zeros is +0.0 (the sum starts at +0.0); float32 right operand
    var special: List[UInt8] = [0x7F, 0x38, 0x00, 0x80]
    var ones: List[Float32] = [1.0, 1.0]
    var cw = List[UInt32](length=2, fill=UInt32(7))
    _ = fp8_gemm_native([Int(cw.unsafe_ptr()), Int(special.unsafe_ptr()), Int(ones.unsafe_ptr())],
                        [2, 1, 2, OP_NN, MX_E4M3, FP8_F32, 127, 127])
    require(_is_nan(cw[0]) and cw[1] == 0, "a NaN element, and a row of zeros of both signs")
    # the NaN scale: every element is NaN, whatever its code
    _ = fp8_gemm_native([Int(cw.unsafe_ptr()), Int(a.unsafe_ptr()), Int(ones.unsafe_ptr())],
                        [2, 1, 2, OP_NN, MX_E4M3, FP8_F32, 255, 127])
    require(_is_nan(cw[0]) and _is_nan(cw[1]), "the scale byte 255")
    _ = len(special)
    _ = len(a)
    _ = len(ones)
    _ = len(ones)
    # THE FOLD: k = 385 is four leaves (0 .. 127, 128 .. 255, 256 .. 383, 384). At the scale 2^4 (byte 131) 0x78 is 2^12 and
    # 0x18 is 1: the products are 2^24 at step 0 and 1 at steps 256 and 384, so the leaves are 2^24, 0, 1, 1 and the tree
    # adds (2^24 + 0) + (1 + 1) = 16777218 exactly. One chain, or a leaf of 129 steps, adds 1 to 2^24 and loses it.
    var long_a = List[UInt8](length=385, fill=UInt8(0))
    var long_b = List[UInt8](length=385, fill=UInt8(0))
    for p in [0, 256, 384]:
        long_a[p] = UInt8(0x78) if p == 0 else UInt8(0x18)
        long_b[p] = UInt8(0x78) if p == 0 else UInt8(0x18)
    c = _product(1, 1, 385, OP_NN, long_a, MX_E4M3, 131, long_b, MX_E4M3, 131)
    require(c[0] == 16777218.0, "four leaves folded by the tree: 2^24 + 2, got " + String(c[0]))


def test_conversions() raises:
    var state = UInt32(950)
    for element in [MX_E4M3, MX_E5M2]:
        for saturate in range(2):
            for count in [1, 31, 32, 33, 1000, 70000]:
                var label = "element " + String(element) + " saturate " + String(saturate) + " count " + String(count)
                var x = _words(count, state)
                if count > 40:
                    x[count - 3] = UInt32(0x7FC00001)  # a NaN: it is its element's NaN and moves no scale
                    x[count // 2] = UInt32(0x44800000)  # the largest magnitude, 1024, far from the tensor's start
                var codes = List[UInt8](length=count, fill=UInt8(9))
                var scale = List[UInt32](length=1, fill=UInt32(999))
                _ = fp8_pack_native([Int(codes.unsafe_ptr()), Int(scale.unsafe_ptr()), Int(x.unsafe_ptr())],
                                    [count, element, saturate])
                # the block rule with the tensor as its one block, written out
                var largest = UInt32(0)
                for i in range(count):
                    var magnitude = x[i] & 0x7FFFFFFF
                    if magnitude <= 0x7F800000:
                        largest = max(largest, min(magnitude, UInt32(0x7F7FFFFF)))
                var want_scale = UInt32(0)
                comptime for e in range(2):  # (MX_E4M3 is 0, MX_E5M2 is 1)
                    if element == e:
                        want_scale = mx_scale_byte[e](largest)
                require(scale[0] == want_scale, label + ": the scale byte is " + String(scale[0]) + ", want "
                        + String(want_scale))
                var limit = UInt32(mx_limit(element, saturate != 0))
                var values = List[UInt32](length=count, fill=UInt32(5))
                _ = fp8_unpack_native([Int(values.unsafe_ptr()), Int(codes.unsafe_ptr())],
                                      [count, element, Int(scale[0])])
                for i in range(count):
                    var want_code = UInt32(0)
                    var want_value = UInt32(0)
                    comptime for e in range(2):
                        if element == e:
                            want_code = mx_pack_value[e](x[i], want_scale, limit)
                            want_value = mx_unpack_value[e](want_code, want_scale)
                    require(codes[i].cast[DType.uint32]() == want_code, label + ": code " + String(i))
                    require(values[i] == want_value, label + ": value " + String(i))
                _ = len(x)  # read through their addresses above
                _ = len(codes)
    # every code at four scales
    var every = List[UInt8](length=256, fill=UInt8(0))
    for code in range(256):
        every[code] = UInt8(code)
    for scale in [0, 127, 254, 255]:
        var values = List[UInt32](length=256, fill=UInt32(5))
        _ = fp8_unpack_native([Int(values.unsafe_ptr()), Int(every.unsafe_ptr())], [256, MX_E5M2, scale])
        for code in range(256):
            var want = mx_unpack_value[MX_E5M2](UInt32(code), UInt32(scale))
            require(values[code] == want, "E5M2 code " + String(code) + " at the scale byte " + String(scale))
            if scale == 255:
                require(values[code] == _NAN, "the scale byte 255 is NaN for every code")
    _ = len(every)
    # by hand: 1, 2 and -0.5 have the largest magnitude 2, so the scale is 2 / 2^8 = 2^-7 (byte 120); 128 is 0x70, 256 0x78
    # and -64 0xE8
    var three: List[Float32] = [1.0, 2.0, -0.5]
    var three_codes = List[UInt8](length=3, fill=UInt8(0))
    var three_scale = List[UInt32](length=1, fill=UInt32(0))
    _ = fp8_pack_native([Int(three_codes.unsafe_ptr()), Int(three_scale.unsafe_ptr()), Int(three.unsafe_ptr())],
                        [3, MX_E4M3, 1])
    require(three_scale[0] == 120 and three_codes[0] == 0x70 and three_codes[1] == 0x78 and three_codes[2] == 0xE8,
            "to_fp8([1, 2, -0.5]) by hand")
    _ = len(three)


def _block_contract(m: Int, n: Int, k: Int, ka: Int, kb: Int, mut state: UInt32) raises:
    """product_mx(A, B) is the float32 product of the unpacked rows by the unpacked rows, for operands given as numbers and as
    codes with their scales. 4-bit rows of an odd count are unpacked whole: the element 0 past them is a step."""
    var label = ("blocks: m " + String(m) + " n " + String(n) + " k " + String(k) + " elements " + String(ka) + " "
                 + String(kb))
    var bytes = mx_code_bytes(ka, k)
    var across = mx_blocks(k)
    var steps = 2 * bytes if ka == MX_E2M1 else bytes
    var a = _words(m * k, state)
    var b = _words(n * k, state)
    for i in range(0, m * k, 32):  # small-loop(a fixture's blocks, each at a size of its own)
        a[i] = UInt32(0x3F800000) + (((_next(state) >> 9) % 12) << 23)
    if m > 1:
        a[k + k - 1] = UInt32(0x7FC00001)  # a NaN in the last block of a's second row
    var a_codes = List[UInt8](length=m * bytes, fill=UInt8(0))
    var a_scales = List[UInt8](length=m * across, fill=UInt8(0))
    var b_codes = List[UInt8](length=n * bytes, fill=UInt8(0))
    var b_scales = List[UInt8](length=n * across, fill=UInt8(0))
    var ac = Int(a_codes.unsafe_ptr())
    var az = Int(a_scales.unsafe_ptr())
    var bc = Int(b_codes.unsafe_ptr())
    var bz = Int(b_scales.unsafe_ptr())
    _ = mx_pack_native([ac, az, Int(a.unsafe_ptr())], [m, k, ka, 1])
    _ = mx_pack_native([bc, bz, Int(b.unsafe_ptr())], [n, k, kb, 1])
    var a_values = List[UInt32](length=m * steps, fill=UInt32(0))
    var b_values = List[UInt32](length=n * steps, fill=UInt32(0))
    _ = mx_unpack_native([Int(a_values.unsafe_ptr()), ac, az], [m, steps, ka])
    _ = mx_unpack_native([Int(b_values.unsafe_ptr()), bc, bz], [n, steps, kb])
    var want = List[UInt32](length=m * n, fill=UInt32(1))
    _ = gemm_native(Int(want.unsafe_ptr()), Int(a_values.unsafe_ptr()), Int(b_values.unsafe_ptr()), [m, n, steps, OP_NT])
    var numbers = List[UInt32](length=m * n, fill=UInt32(2))
    var codes = List[UInt32](length=m * n, fill=UInt32(3))
    var mixed = List[UInt32](length=m * n, fill=UInt32(4))
    _ = mx_rows_gemm_native([Int(numbers.unsafe_ptr()), Int(a.unsafe_ptr()), 0, Int(b.unsafe_ptr()), 0],
                            [m, n, bytes, k, k, ka, kb])
    _ = mx_rows_gemm_native([Int(codes.unsafe_ptr()), ac, az, bc, bz], [m, n, bytes, 0, 0, ka, kb])
    _ = mx_rows_gemm_native([Int(mixed.unsafe_ptr()), Int(a.unsafe_ptr()), 0, bc, bz], [m, n, bytes, k, 0, ka, kb])
    for i in range(m * n):  # small-loop(a fixture's product)
        require(_same_word(numbers[i], want[i]), label + ": cell " + String(i) + " of the numbers is " + String(numbers[i])
                + ", the float32 product of the unpacked rows " + String(want[i]))
        require(_same_word(codes[i], want[i]), label + ": cell " + String(i) + " of the codes is " + String(codes[i]))
        require(_same_word(mixed[i], want[i]), label + ": cell " + String(i) + " of numbers by codes is " + String(mixed[i]))
    _ = len(a)  # read through their addresses above
    _ = len(b)
    _ = len(a_codes)
    _ = len(a_scales)
    _ = len(b_codes)
    _ = len(b_scales)
    _ = len(a_values)
    _ = len(b_values)


def test_block_scaled_product_is_the_float32_product_of_the_unpacked_rows() raises:
    """Rows of one element, of one block less one and more one, and past the profile's leaf of 128 steps; the pairs of
    elements of linalg.matmul_mxfp8, and matmul_mxfp4's."""
    var state = UInt32(1320)
    var left: List[Int] = [MX_E4M3, MX_E4M3, MX_E5M2, MX_E5M2, MX_E2M1]
    var right: List[Int] = [MX_E4M3, MX_E5M2, MX_E4M3, MX_E5M2, MX_E2M1]
    for k in [1, 31, 33, 129, 300]:  # small-loop(the rows' lengths)
        for pair in range(len(left)):  # small-loop(the pairs)
            _block_contract(3, 2, k, left[pair], right[pair], state)
    # k = 131201: leaves of 129 steps, which end inside a block
    _block_contract(1, 1, 131201, MX_E4M3, MX_E4M3, state)


def test_one_scale_conversions_of_16_and_4_bits() raises:
    """linalg.to_fp16, to_fp4 and the way back: every code against the cells' one rule at the largest magnitude's scale. Rows
    of 33 end half a byte in 4-bit codes, and the next begins on a byte."""
    var state = UInt32(13200)
    var rows = 40
    var cols = 33
    var count = rows * cols
    var x = _words(count, state)
    x[count - 1] = UInt32(0x44800000)  # the largest magnitude, 1024, last: the scales are 2^(10 - 15) and 2^(10 - 2)
    var halves = List[UInt16](length=count, fill=UInt16(9))
    var fours = List[UInt8](length=rows * 17, fill=UInt8(255))
    var scales = List[UInt32](length=2, fill=UInt32(999))
    var scales_at = Int(scales.unsafe_ptr())
    _ = fp8_pack_native([Int(halves.unsafe_ptr()), scales_at, Int(x.unsafe_ptr())], [count, MX_F16, 1])
    _ = fp8_pack_native([Int(fours.unsafe_ptr()), scales_at + 4, Int(x.unsafe_ptr())], [count, MX_E2M1, 1, cols])
    require(scales[0] == 122 and scales[1] == 135, "the scale bytes of 1024: " + String(scales[0]) + ", " + String(scales[1]))
    var wide = List[UInt32](length=count, fill=UInt32(1))
    var narrow = List[UInt32](length=count, fill=UInt32(1))
    _ = fp8_unpack_native([Int(wide.unsafe_ptr()), Int(halves.unsafe_ptr())], [count, MX_F16, 122])
    _ = fp8_unpack_native([Int(narrow.unsafe_ptr()), Int(fours.unsafe_ptr())], [count, MX_E2M1, 135, cols])
    for i in range(count):  # small-loop(a fixture's elements)
        var half = mx_pack_value[MX_F16](x[i], UInt32(122), UInt32(mx_limit(MX_F16, True)))
        var four = mx_pack_value[MX_E2M1](x[i], UInt32(135), UInt32(mx_limit(MX_E2M1, True)))
        var pair = fours[(i // cols) * 17 + (i % cols) // 2].cast[DType.uint32]()
        require(halves[i].cast[DType.uint32]() == half, "binary16 code " + String(i))
        require(((pair >> UInt32(4 * ((i % cols) % 2))) & 15) == four, "4-bit code " + String(i))
        require(wide[i] == mx_unpack_value[MX_F16](half, UInt32(122)), "binary16 value " + String(i))
        require(narrow[i] == mx_unpack_value[MX_E2M1](four, UInt32(135)), "4-bit value " + String(i))
    for r in range(rows):  # small-loop(a fixture's rows)
        require(fours[r * 17 + 16] < 16, "an odd row of 4-bit codes leaves its last high half 0")
    # a NaN: the 4-bit format has none, so the scale says it and the codes are 0
    x[5] = UInt32(0x7FC00001)
    _ = fp8_pack_native([Int(fours.unsafe_ptr()), scales_at, Int(x.unsafe_ptr())], [count, MX_E2M1, 1, cols])
    require(scales[0] == 255 and fours[0] == 0 and fours[rows * 17 - 1] == 0, "an array of 4-bit codes that holds a NaN")
    _ = len(x)  # read through their addresses above
    _ = len(halves)
    _ = len(fours)


def test_strides() raises:
    # the float32 contract's section 3: A is m x k row-major (NN, NT) or k x m (TN); B is k x n (NN, TN) or n x k (NT)
    var m = 3
    var n = 5
    var k = 7
    var nn = operand_strides(OP_NN, m, n, k)
    var nt = operand_strides(OP_NT, m, n, k)
    var tn = operand_strides(OP_TN, m, n, k)
    require(nn[0] == k and nn[1] == 1 and nn[2] == n and nn[3] == 1, "OP_NN strides")
    require(nt[0] == k and nt[1] == 1 and nt[2] == 1 and nt[3] == k, "OP_NT strides")
    require(tn[0] == 1 and tn[1] == m and tn[2] == n and tn[3] == 1, "OP_TN strides")


def _refused(params: List[Int], words: String) raises:
    var c = List[UInt32](length=4, fill=UInt32(0))
    var a = List[UInt32](length=4, fill=UInt32(0))
    var refused = False
    try:
        _ = fp8_gemm_native([Int(c.unsafe_ptr()), Int(a.unsafe_ptr()), Int(a.unsafe_ptr())], params)
    except e:
        refused = True
        require(words in String(e), "the refusal holds '" + words + "', got: " + String(e))
    require(refused, "a request that must be refused ran: " + words)
    _ = len(c)
    _ = len(a)


def test_refusals() raises:
    _refused([2, 2, 2, OP_NN, FP8_F32, FP8_F32, FP8_SCALE_ONE, FP8_SCALE_ONE], "two float32 operands")
    _refused([2, 2, 2, OP_NN, MX_E4M3, MX_E4M3, 256, FP8_SCALE_ONE], "a byte")
    _refused([2, 2, 2, OP_NN, 2, MX_E4M3, FP8_SCALE_ONE, FP8_SCALE_ONE], "unknown kind")
    _refused([2, 2, 2, 3, MX_E4M3, MX_E4M3, FP8_SCALE_ONE, FP8_SCALE_ONE], "op must be")
    _refused([0, 2, 2, OP_NN, MX_E4M3, MX_E4M3, FP8_SCALE_ONE, FP8_SCALE_ONE], "positive")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
