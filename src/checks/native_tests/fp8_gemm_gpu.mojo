# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MATRIX PRODUCTS WITH FP8 OPERANDS on a GPU column (lane w950, 2026-12-26; gemm/operand_device.mojo): for each fixture the
device's bytes are the host column's (gemm/host/operand_host.mojo), with the arrays given by host address and with every array
lent where it lies on the device, and the product is the float32 product of the decoded operands as this GPU library
computes it (gemm/linalg_native.mojo `gemm_native`): the contract of gemm/operand_cells.mojo, on the device.

THE SHAPES cross what the launches are cut by: products of 255, 256 and 257 cells (a block of the launch is FP8_TPB = 256
threads, gemm/operand_device.mojo) with k of 1, 128, 129 and 385 (the profile's leaf of 128 steps,
core/gemm_contract_leaf.mojo:19); tensors of 31, 32 and 33 elements (a thread of the pack writes FP8_PACK_RUN = 32), of
1023, 1024 and 1025 (a thread of the largest magnitude folds FP8_RUN = 1024) and of 1048600 (more than 1024 runs: the second level folds two words), the largest magnitude in
the tensor's last run. The block-scaled conversions of the same table (gemm/mx_device.mojo against gemm/host/mx_host.mojo)
are here too. This file holds no kernel."""
from std.testing import TestSuite
from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from core.train_dev_pool import (
    train_dev_alloc, train_dev_free, train_dev_get_bytes, train_dev_put_bytes, train_dev_view, train_dev_words,
)
from gemm.contract import OP_NN, OP_NT, OP_TN
from gemm.operand_cells import FP8_F32
from gemm.operand_device import (
    fp8_gemm_native as fp8_gemm_gpu, mx_rows_gemm_native as mx_gemm_gpu, operand_pack_native as fp8_pack_gpu,
    operand_unpack_native as fp8_unpack_gpu,
)
from gemm.host.operand_host import (
    fp8_gemm_native as fp8_gemm_host, mx_rows_gemm_native as mx_gemm_host, operand_pack_native as fp8_pack_host,
    operand_unpack_native as fp8_unpack_host,
)
from gemm.linalg_native import gemm_native as gemm_f32_gpu
from gemm.host.mx_host import mx_pack_native as mx_pack_host, mx_unpack_native as mx_unpack_host
from gemm.mx_cells import MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, mx_blocks, mx_code_bytes
from gemm.mx_device import mx_pack_native as mx_pack_gpu, mx_unpack_native as mx_unpack_gpu


def _next(mut state: UInt32) -> UInt32:
    state = state * 1664525 + 1013904223
    return state ^ (state >> 13)


def _is_nan(word: UInt32) -> Bool:
    return (word & 0x7FFFFFFF) > 0x7F800000


def _bytes(count: Int, mut state: UInt32) -> List[UInt8]:
    var v = List[UInt8](length=max(count, 1), fill=UInt8(0))
    for i in range(count):  # small-loop: a small fixture
        v[i] = (_next(state) >> 9).cast[DType.uint8]()
    return v^


def _words(count: Int, mut state: UInt32) -> List[UInt32]:
    """Float32 words of moderate size, with subnormals and zeros of both signs among them."""
    var v = List[UInt32](length=max(count, 1), fill=UInt32(0))
    for i in range(count):  # small-loop: a fixture
        var word = _next(state)
        v[i] = (word & 0x807FFFFF) | ((120 + ((word >> 24) % 14)) << 23)
        if i % 11 == 5:
            v[i] = word & 0x807FFFFF
        elif i % 13 == 7:
            v[i] = word & 0x80000000
    return v^


def _put(ctx: DeviceContext, address: Int, nbytes: Int) raises -> Int:
    """A device array holding the `nbytes` bytes at host `address`: its handle."""
    var h = train_dev_alloc(ctx, train_dev_words(nbytes, 1))
    train_dev_put_bytes(ctx, h, address, nbytes)
    return h


def _there(ctx: DeviceContext, h: Int) raises -> Int:
    """The device address of device array `h`'s words."""
    var words = train_dev_view(ctx, h, 1, "an operand")
    var at = Int(words.unsafe_ptr())
    _ = words^  # a view: the device array's owner keeps the words
    return at


def _same32(label: String, a: List[UInt32], b: List[UInt32], count: Int, nan_same: Bool = False) raises:
    for i in range(count):  # small-loop: a small result
        if a[i] != b[i] and not (nan_same and _is_nan(a[i]) and _is_nan(b[i])):
            raise Error(label + ": word " + String(i) + " is " + String(a[i]) + " and " + String(b[i]))


def _same8(label: String, a: List[UInt8], b: List[UInt8], count: Int) raises:
    for i in range(count):  # small-loop: a small result
        if a[i] != b[i]:
            raise Error(label + ": byte " + String(i) + " differs")


def _product(ctx: DeviceContext, m: Int, n: Int, k: Int, op: Int, ka: Int, kb: Int, sa: Int, sb: Int,
             mut state: UInt32) raises:
    var label = ("m " + String(m) + " n " + String(n) + " k " + String(k) + " op " + String(op) + " kinds " + String(ka)
                 + " " + String(kb))
    var cells = m * n
    var a_codes = _bytes(m * k, state)
    var b_codes = _bytes(n * k, state)
    var a_words = _words(m * k, state)
    var b_words = _words(n * k, state)
    var a_at = Int(a_codes.unsafe_ptr())
    var b_at = Int(b_codes.unsafe_ptr())
    var a_bytes = m * k
    var b_bytes = n * k
    if ka == FP8_F32:
        a_at = Int(a_words.unsafe_ptr())
        a_bytes = 4 * m * k
    else:
        _ = fp8_unpack_host([Int(a_words.unsafe_ptr()), a_at], [m * k, ka, sa])
    if kb == FP8_F32:
        b_at = Int(b_words.unsafe_ptr())
        b_bytes = 4 * n * k
    else:
        _ = fp8_unpack_host([Int(b_words.unsafe_ptr()), b_at], [n * k, kb, sb])
    var params: List[Int] = [m, n, k, op, ka, kb, sa, sb]
    var host = List[UInt32](length=cells, fill=UInt32(1))
    var gpu = List[UInt32](length=cells, fill=UInt32(2))
    var lent = List[UInt32](length=cells, fill=UInt32(3))
    var plain = List[UInt32](length=cells, fill=UInt32(4))
    _ = fp8_gemm_host([Int(host.unsafe_ptr()), a_at, b_at], params)
    _ = fp8_gemm_gpu([Int(gpu.unsafe_ptr()), a_at, b_at], params)
    # a NaN cell is any NaN word here: the word an addition makes of a NaN is the processor's (an NVIDIA GPU 0x7FFFFFFF,
    # an x86 host 0xFFC00000), and the RESULT's publishing pass writes the one NaN word for the caller
    # (core/nan_canon.mojo); every other word is compared bit for bit
    _same32(label + ": host addresses == host column", gpu, host, cells, True)
    var ha = _put(ctx, a_at, a_bytes)
    var hb = _put(ctx, b_at, b_bytes)
    var hc = train_dev_alloc(ctx, cells)
    _ = fp8_gemm_gpu([_there(ctx, hc), _there(ctx, ha), _there(ctx, hb)], params, 7)
    train_dev_get_bytes(ctx, hc, Int(lent.unsafe_ptr()), 4 * cells)
    _same32(label + ": lent arrays == host column", lent, host, cells, True)
    # the contract on the device: the float32 product of the decoded operands, by this library's float32 kernels
    _ = gemm_f32_gpu(Int(plain.unsafe_ptr()), Int(a_words.unsafe_ptr()), Int(b_words.unsafe_ptr()), [m, n, k, op])
    _same32(label + ": == the float32 product of the decoded operands", gpu, plain, cells, True)
    for h in [ha, hb, hc]:  # small-loop: the fixture's handles
        train_dev_free(ctx, h)
    _ = len(a_codes)  # read through their addresses above
    _ = len(b_codes)
    _ = len(a_words)
    _ = len(b_words)


def test_fp8_products_on_the_device() raises:
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var state = UInt32(20261226)
    var shapes: List[Int] = [15, 17, 16, 16, 257, 1, 1, 257, 3, 5]
    var ks: List[Int] = [1, 128, 129, 385]
    var kinds: List[Int] = [MX_E4M3, MX_E4M3, MX_E4M3, MX_E5M2, MX_E5M2, FP8_F32, FP8_F32, MX_E4M3]
    var ops: List[Int] = [OP_NN, OP_NT, OP_TN]
    var left_scales: List[Int] = [127, 120, 0, 143]
    var right_scales: List[Int] = [127, 131, 254, 111]
    var turn = 0
    for s in range(len(shapes) // 2):  # small-loop: the fixtures
        for ki in range(len(ks)):  # small-loop
            var pair = turn % (len(kinds) // 2)
            _product(ctx, shapes[2 * s], shapes[2 * s + 1], ks[ki], ops[turn % 3], kinds[2 * pair], kinds[2 * pair + 1],
                     left_scales[turn % 4], right_scales[turn % 4], state)
            turn += 1
    # k = 131201: more than CONTRACT_MAX_LEAVES (1024) leaves of 128, so the leaf rule's other arm (a leaf of
    # ceil(k / 1024) = 129 steps, 1018 leaves, a ten-level tree with carries; core/gemm_contract_leaf.mojo
    # contract_leaf_size)
    _product(ctx, 1, 3, 131201, OP_NT, MX_E5M2, FP8_F32, 131, 127, state)
    _product(ctx, 2, 1, 131201, OP_TN, MX_E4M3, MX_E4M3, 120, 127, state)


def test_fp8_conversions_on_the_device() raises:
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var state = UInt32(950)
    for count in [1, 31, 32, 33, 1023, 1024, 1025, 1048600]:  # small-loop: the fixtures
        var x = _words(count, state)
        if count > 40:
            x[count - 3] = UInt32(0x7FC00001)  # a NaN
            x[count - 2] = UInt32(0x44800000)  # the largest magnitude, 1024, in the tensor's last run
        for element in [MX_E4M3, MX_E5M2]:  # small-loop: the two formats
            for saturate in range(2):  # small-loop: the two methods
                var label = "count " + String(count) + " element " + String(element) + " saturate " + String(saturate)
                var params: List[Int] = [count, element, saturate]
                var codes_host = List[UInt8](length=count, fill=UInt8(1))
                var codes_gpu = List[UInt8](length=count, fill=UInt8(2))
                var codes_lent = List[UInt8](length=count, fill=UInt8(3))
                var scale_host = List[UInt32](length=1, fill=UInt32(997))
                var scale_gpu = List[UInt32](length=1, fill=UInt32(998))
                var scale_lent = List[UInt32](length=1, fill=UInt32(999))
                _ = fp8_pack_host([Int(codes_host.unsafe_ptr()), Int(scale_host.unsafe_ptr()), Int(x.unsafe_ptr())], params)
                _ = fp8_pack_gpu([Int(codes_gpu.unsafe_ptr()), Int(scale_gpu.unsafe_ptr()), Int(x.unsafe_ptr())], params)
                _same8(label + ": codes, host addresses == host column", codes_gpu, codes_host, count)
                if scale_gpu[0] != scale_host[0]:
                    raise Error(label + ": the scale byte is " + String(scale_gpu[0]) + ", the host column's "
                                + String(scale_host[0]))
                var hx = _put(ctx, Int(x.unsafe_ptr()), 4 * count)
                var hcodes = train_dev_alloc(ctx, train_dev_words(count, 1))
                _ = fp8_pack_gpu([_there(ctx, hcodes), Int(scale_lent.unsafe_ptr()), _there(ctx, hx)], params, 5)
                train_dev_get_bytes(ctx, hcodes, Int(codes_lent.unsafe_ptr()), count)
                _same8(label + ": codes, lent arrays == host column", codes_lent, codes_host, count)
                if scale_lent[0] != scale_host[0]:
                    raise Error(label + ": the scale byte of the lent call is " + String(scale_lent[0]))
                var unpack: List[Int] = [count, element, Int(scale_host[0])]
                var values_host = List[UInt32](length=count, fill=UInt32(1))
                var values_gpu = List[UInt32](length=count, fill=UInt32(2))
                var values_lent = List[UInt32](length=count, fill=UInt32(3))
                _ = fp8_unpack_host([Int(values_host.unsafe_ptr()), Int(codes_host.unsafe_ptr())], unpack)
                _ = fp8_unpack_gpu([Int(values_gpu.unsafe_ptr()), Int(codes_host.unsafe_ptr())], unpack)
                _same32(label + ": values, host addresses == host column", values_gpu, values_host, count)
                var hvalues = train_dev_alloc(ctx, count)
                _ = fp8_unpack_gpu([_there(ctx, hvalues), _there(ctx, hcodes)], unpack, 3)
                train_dev_get_bytes(ctx, hvalues, Int(values_lent.unsafe_ptr()), 4 * count)
                _same32(label + ": values, lent arrays == host column", values_lent, values_host, count)
                for h in [hx, hcodes, hvalues]:  # small-loop: the fixture's handles
                    train_dev_free(ctx, h)
                _ = len(codes_host)  # read through their addresses above
                _ = len(scale_host)
                _ = len(scale_gpu)
                _ = len(scale_lent)
        _ = len(x)


def test_block_scaled_conversions_on_the_device() raises:
    """The block-scaled FP8 and FP4 conversions (gemm/mx_cells.mojo; lane w946): lent arrays, host addresses and the host
    column give the same bytes, over arbitrary words (NaN, infinities, subnormals) and words close in size, in rows of 77
    (two blocks and a short one, an odd row)."""
    var rows = 6
    var cols = 77
    var count = rows * cols
    var x = List[UInt32](capacity=count)
    var state = UInt32(20261226)
    for i in range(count):  # small-loop: a small fixture
        var word = _next(state)
        if i >= count // 2:
            word = (word & 0x80780000) | ((100 + ((word >> 25) % 12)) << 23)  # few fraction bits: ties
        # a NaN in a full block, one in a short block, and an infinity alone in a short block
        if i == 40 or i == cols + 70:
            word = UInt32(0x7FC00001)
        elif i == 3 * cols - 1:
            word = UInt32(0xFF800000)
        x.append(word)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    for element in [MX_E4M3, MX_E5M2, MX_E2M1]:  # small-loop: the three formats
        var label = "blocks of element " + String(element)
        var code_count = rows * mx_code_bytes(element, cols)
        var scale_count = rows * mx_blocks(cols)
        var params: List[Int] = [rows, cols, element]
        var pack_params: List[Int] = [rows, cols, element, 1]
        var codes_host = List[UInt8](length=code_count, fill=UInt8(1))
        var codes_gpu = List[UInt8](length=code_count, fill=UInt8(2))
        var codes_lent = List[UInt8](length=code_count, fill=UInt8(3))
        var scales_host = List[UInt8](length=scale_count, fill=UInt8(1))
        var scales_gpu = List[UInt8](length=scale_count, fill=UInt8(2))
        var scales_lent = List[UInt8](length=scale_count, fill=UInt8(3))
        # the overflow method of the 8-bit elements first, then the saturate method, whose bytes the rest reads
        for saturate in range(1 if element == MX_E2M1 else 0, 2):  # small-loop: the two methods
            pack_params[3] = saturate
            var which = label + " saturate " + String(saturate)
            _ = mx_pack_gpu([Int(codes_gpu.unsafe_ptr()), Int(scales_gpu.unsafe_ptr()), Int(x.unsafe_ptr())], pack_params)
            _ = mx_pack_host([Int(codes_host.unsafe_ptr()), Int(scales_host.unsafe_ptr()), Int(x.unsafe_ptr())],
                             pack_params)
            _same8(which + ": codes, host addresses == host column", codes_gpu, codes_host, code_count)
            _same8(which + ": scales, host addresses == host column", scales_gpu, scales_host, scale_count)
        var hx = _put(ctx, Int(x.unsafe_ptr()), 4 * count)
        var hcodes = train_dev_alloc(ctx, train_dev_words(code_count, 1))
        var hscales = train_dev_alloc(ctx, train_dev_words(scale_count, 1))
        _ = mx_pack_gpu([_there(ctx, hcodes), _there(ctx, hscales), _there(ctx, hx)], pack_params, 7)
        train_dev_get_bytes(ctx, hcodes, Int(codes_lent.unsafe_ptr()), code_count)
        train_dev_get_bytes(ctx, hscales, Int(scales_lent.unsafe_ptr()), scale_count)
        _same8(label + ": codes, lent arrays == host column", codes_lent, codes_host, code_count)
        _same8(label + ": scales, lent arrays == host column", scales_lent, scales_host, scale_count)
        var values_host = List[UInt32](length=count, fill=UInt32(1))
        var values_gpu = List[UInt32](length=count, fill=UInt32(2))
        var values_lent = List[UInt32](length=count, fill=UInt32(3))
        _ = mx_unpack_host([Int(values_host.unsafe_ptr()), Int(codes_host.unsafe_ptr()), Int(scales_host.unsafe_ptr())],
                           params)
        _ = mx_unpack_gpu([Int(values_gpu.unsafe_ptr()), Int(codes_host.unsafe_ptr()), Int(scales_host.unsafe_ptr())], params)
        _same32(label + ": values, host addresses == host column", values_gpu, values_host, count)
        var hvalues = train_dev_alloc(ctx, count)
        _ = mx_unpack_gpu([_there(ctx, hvalues), _there(ctx, hcodes), _there(ctx, hscales)], params, 7)
        train_dev_get_bytes(ctx, hvalues, Int(values_lent.unsafe_ptr()), 4 * count)
        _same32(label + ": values, lent arrays == host column", values_lent, values_host, count)
        for h in [hx, hcodes, hscales, hvalues]:  # small-loop: the fixture's handles
            train_dev_free(ctx, h)
        _ = len(codes_host)  # read through their addresses above
        _ = len(scales_host)
    _ = len(x)


def _block_product(ctx: DeviceContext, m: Int, n: Int, k: Int, ka: Int, kb: Int, mut state: UInt32) raises:
    """Rows of k numbers by rows, block-scaled (gemm/operand_cells.mojo ROWS OF BLOCKS): the device's words are the host
    column's, for float32 operands at host addresses, and for codes with their scales lent where they lie."""
    var label = ("blocks: m " + String(m) + " n " + String(n) + " k " + String(k) + " elements " + String(ka) + " "
                 + String(kb))
    var cells = m * n
    var bytes = mx_code_bytes(ka, k)
    var across = mx_blocks(k)
    var a = _words(m * k, state)
    var b = _words(n * k, state)
    for i in range(0, m * k, 32):  # small-loop: a fixture's blocks, each at a size of its own
        a[i] = UInt32(0x3F800000) + (((_next(state) >> 9) % 12) << 23)
    var host = List[UInt32](length=cells, fill=UInt32(1))
    var gpu = List[UInt32](length=cells, fill=UInt32(2))
    var lent = List[UInt32](length=cells, fill=UInt32(3))
    var a_at = Int(a.unsafe_ptr())
    var b_at = Int(b.unsafe_ptr())
    var numbers: List[Int] = [m, n, bytes, k, k, ka, kb]
    _ = mx_gemm_host([Int(host.unsafe_ptr()), a_at, 0, b_at, 0], numbers)
    _ = mx_gemm_gpu([Int(gpu.unsafe_ptr()), a_at, 0, b_at, 0], numbers)
    _same32(label + ": numbers at host addresses == host column", gpu, host, cells, True)
    var codes = List[UInt8](length=(m + n) * bytes, fill=UInt8(0))
    var scales = List[UInt8](length=(m + n) * across, fill=UInt8(0))
    var codes_at = Int(codes.unsafe_ptr())
    var scales_at = Int(scales.unsafe_ptr())
    _ = mx_pack_host([codes_at, scales_at, a_at], [m, k, ka, 1])
    _ = mx_pack_host([codes_at + m * bytes, scales_at + m * across, b_at], [n, k, kb, 1])
    var ha = _put(ctx, codes_at, m * bytes)
    var hb = _put(ctx, codes_at + m * bytes, n * bytes)
    var hsa = _put(ctx, scales_at, m * across)
    var hsb = _put(ctx, scales_at + m * across, n * across)
    var hc = train_dev_alloc(ctx, cells)
    _ = mx_gemm_gpu([_there(ctx, hc), _there(ctx, ha), _there(ctx, hsa), _there(ctx, hb), _there(ctx, hsb)],
                    [m, n, bytes, 0, 0, ka, kb], 31)
    train_dev_get_bytes(ctx, hc, Int(lent.unsafe_ptr()), 4 * cells)
    _same32(label + ": lent codes and scales == host column", lent, host, cells, True)
    for h in [ha, hb, hsa, hsb, hc]:  # small-loop: the fixture's handles
        train_dev_free(ctx, h)
    _ = len(a)  # read through their addresses above
    _ = len(b)
    _ = len(codes)
    _ = len(scales)


def test_block_scaled_products_on_the_device() raises:
    """k of 1, 31, 33, 129 and 300 (a block boundary inside a row, a short last block, more than one leaf of 128), and more
    cells than a launch's block has threads."""
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var state = UInt32(1320)
    _block_product(ctx, 3, 5, 1, MX_E4M3, MX_E4M3, state)
    _block_product(ctx, 5, 3, 31, MX_E2M1, MX_E2M1, state)
    _block_product(ctx, 129, 2, 33, MX_E4M3, MX_E5M2, state)
    _block_product(ctx, 2, 3, 129, MX_E2M1, MX_E2M1, state)
    _block_product(ctx, 2, 3, 300, MX_E5M2, MX_E4M3, state)
    _block_product(ctx, 1, 2, 300, MX_E5M2, MX_E5M2, state)


def test_one_scale_conversions_of_16_and_4_bits_on_the_device() raises:
    """linalg.to_fp16, to_fp4 and the way back (gemm/operand_device.mojo): the host column's codes, scale and values. Rows of
    33 end half a byte in 4-bit codes, and the next begins on a byte."""
    var state = UInt32(13200)
    for kind in [MX_F16, MX_E2M1]:  # small-loop: the two formats
        for rows in [1, 40]:  # small-loop: the fixtures
            var cols = 33
            var count = rows * cols
            var label = "one scale, kind " + String(kind) + " rows " + String(rows)
            var x = _words(count, state)
            x[count - 1] = UInt32(0x44800000)  # the largest magnitude, 1024, last
            var held = 2 * count if kind == MX_F16 else rows * mx_code_bytes(kind, cols)
            var codes_host = List[UInt8](length=held, fill=UInt8(1))
            var codes_gpu = List[UInt8](length=held, fill=UInt8(2))
            var scales = List[UInt32](length=2, fill=UInt32(999))
            var scales_at = Int(scales.unsafe_ptr())
            _ = fp8_pack_host([Int(codes_host.unsafe_ptr()), scales_at, Int(x.unsafe_ptr())], [count, kind, 1, cols])
            _ = fp8_pack_gpu([Int(codes_gpu.unsafe_ptr()), scales_at + 4, Int(x.unsafe_ptr())], [count, kind, 1, cols])
            _same8(label + ": codes", codes_gpu, codes_host, held)
            if scales[0] != scales[1]:
                raise Error(label + ": the scale byte is " + String(scales[1]) + ", the host column's " + String(scales[0]))
            var values_host = List[UInt32](length=count, fill=UInt32(1))
            var values_gpu = List[UInt32](length=count, fill=UInt32(2))
            var unpack: List[Int] = [count, kind, Int(scales[0]), cols]
            _ = fp8_unpack_host([Int(values_host.unsafe_ptr()), Int(codes_host.unsafe_ptr())], unpack)
            _ = fp8_unpack_gpu([Int(values_gpu.unsafe_ptr()), Int(codes_host.unsafe_ptr())], unpack)
            _same32(label + ": values", values_gpu, values_host, count)
            _ = len(x)  # read through their addresses above
            _ = len(codes_host)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
