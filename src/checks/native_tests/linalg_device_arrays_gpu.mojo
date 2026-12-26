# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn.linalg` on arrays that lie on the device: for small fixtures, the operation a lent call runs
(gemm/linalg_dispatch.mojo `linalg_lent_operation`; for svdvals and qr's R the pool operations of
x_decomp/resident_lent.mojo) on operands uploaded once into device arrays, its result read back from one, gives the same
bytes as the host-address entry of the GPU image (gemm/linalg_native.mojo) and as the host column the CPU image runs
(gemm/host/linalg_native.mojo). Identical builds only. (Lane vdf-linalg4, 2026-11-24; lane w928 ported it from the second
set of entries, gemm/linalg_dev_arrays.mojo, which had no other reader and is deleted.)
"""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from core.train_dev_pool import (
    train_dev_alloc, train_dev_free, train_dev_put, train_dev_get, train_dev_put_bytes, train_dev_get_bytes,
    train_dev_view, train_dev_words,
)
from core.device_lent import device_words_copy
from core.hostptr import f32_ptr
from core.session_context import sequence_ctx
from gemm.linalg_dispatch import linalg_lent_operation
from x_decomp.linalg_ops_lowbit_run import (
    LIN_OP_DEQUANTIZE_INT15, LIN_OP_DEQUANTIZE_INT8, LIN_OP_FROM_BF16, LIN_OP_FROM_F16, LIN_OP_GEMM, LIN_OP_GEMM_BF16,
    LIN_OP_GEMM_INT15, LIN_OP_GEMM_INT8, LIN_OP_QUANTIZE_INT15, LIN_OP_QUANTIZE_INT8, LIN_OP_TO_BF16,
)
from x_decomp.linalg_ops_lowbit_run import LIN_OP_FROM_MX, LIN_OP_TO_MX
from gemm.mx_cells import MX_E2M1, MX_E4M3, MX_E5M2, mx_blocks, mx_code_bytes
from gemm.mx_device import mx_pack_native as mx_pack_gpu, mx_unpack_native as mx_unpack_gpu
from gemm.host.mx_host import mx_pack_native as mx_pack_host, mx_unpack_native as mx_unpack_host
from x_decomp.resident import pool_alloc, pool_free
from x_decomp.resident_lent import dev_from_lent_run, dev_permute_run, dev_qr_r_run, dev_svdvals_run, dev_to_lent_run
from x_decomp.linalg_door_impl import svdvals_device_at_into, qr_r_device_into
from x_decomp.linalg_host_impl import svdvals_host_at_run, qr_r_host_run
from gemm.linalg_native import gemm_native as gemm_native_gpu
from gemm.linalg_native import (
    quantize_int15_native as quantize_int15_gpu, dequantize_int15_native as dequantize_int15_gpu,
    gemm_int15_native as gemm_int15_gpu, from_f16_native as from_f16_gpu,
)
from gemm.host.linalg_native import (
    quantize_int15_native as quantize_int15_host, dequantize_int15_native as dequantize_int15_host,
    gemm_int15_native as gemm_int15_host, from_f16_native as from_f16_host,
)
from gemm.linalg_native import (
    to_bf16_native as to_bf16_gpu, from_bf16_native as from_bf16_gpu, quantize_int8_native as quantize_int8_gpu,
    dequantize_int8_native as dequantize_int8_gpu, gemm_bf16_native as gemm_bf16_gpu, gemm_int8_native as gemm_int8_gpu,
)
from gemm.host.linalg_native import gemm_native as gemm_native_host
from gemm.host.linalg_native import (
    to_bf16_native as to_bf16_host, from_bf16_native as from_bf16_host, quantize_int8_native as quantize_int8_host,
    dequantize_int8_native as dequantize_int8_host, gemm_bf16_native as gemm_bf16_host, gemm_int8_native as gemm_int8_host,
)
from gemm.contract import OP_NN, OP_NT, OP_TN
from std.memory import bitcast
from std.testing import TestSuite
from std.sys import size_of

comptime _CTX = "MojolearnLinalgDeviceArraysCheckV1"
comptime _FP = MutPointer[Float32, MutUntrackedOrigin]


def _fill(n: Int, salt: Int) -> List[Float32]:
    var v = List[Float32](length=n, fill=0.0)
    for i in range(n):  # small-loop: a small fixture
        v[i] = Float32(((i * 37 + salt * 11) % 67) - 33) / Float32(16.0)
    return v^


def _fp(v: List[Float32]) -> _FP:
    return _FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _same(label: String, a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        raise Error(label + ": lengths differ")
    for i in range(len(a)):  # small-loop: a small result
        if a[i].to_bits() != b[i].to_bits():
            raise Error(label + ": word " + String(i) + " differs")


def _put(ctx: DeviceContext, v: List[Float32]) raises -> Int:
    var h = train_dev_alloc(ctx, len(v))
    train_dev_put(ctx, h, _fp(v), len(v))
    return h


def _get(ctx: DeviceContext, h: Int, n: Int) raises -> List[Float32]:
    var out = List[Float32](length=n, fill=0.0)
    train_dev_get(ctx, h, _fp(out), n)
    return out^


def _there(h: Int) raises -> Int:
    """The device address of device array `h`'s words."""
    var words = train_dev_view(process_ctx[_CTX](), h, 1, "an operand")
    var at = Int(words.unsafe_ptr())
    _ = words^  # a view: the device array's owner keeps the words
    return at


def _lent(op: Int, handles: List[Int], params: List[Int]) raises:
    """Operation `op` of the linalg table with every address on the device, the outputs first."""
    var addresses = List[Int]()
    for i in range(len(handles)):  # small-loop: the operation's few arrays
        addresses.append(_there(handles[i]))
    var words: List[Int] = [op, (1 << len(handles)) - 1]
    words.extend(params.copy())
    _ = linalg_lent_operation(addresses, words)


def _svdvals_lent(a: Int, s: Int, n_rows: Int, n_cols: Int, wide: Bool) raises:
    """linalg.svdvals of device array `a` into `s`, as `LinKit.lend`, `svdvals` and `land` run it."""
    var x = pool_alloc(n_rows * n_cols)
    var tall = pool_alloc(n_rows * n_cols)
    var values = pool_alloc(n_cols)
    _ = dev_from_lent_run(_there(a), x if wide else tall, n_rows * n_cols)
    if wide:  # the operand is n_cols x n_rows: its axes in the other order
        _ = dev_permute_run(x, tall, [x, tall, 2, n_rows, n_cols, 1, 1, 1, 1, 1, 1, 1, n_rows, 0, 0, 0, 0, 0, 0])
    _ = dev_svdvals_run(tall, values, n_rows, n_cols)
    _ = dev_to_lent_run(values, _there(s), n_cols)
    pool_free(x)
    pool_free(tall)
    pool_free(values)


def _qr_r_lent(a: Int, r: Int, rows: Int, cols: Int) raises:
    """linalg.qr(mode='r')'s R of the tall device array `a` into `r`."""
    var x = pool_alloc(rows * cols)
    var factor = pool_alloc(cols * cols)
    _ = dev_from_lent_run(_there(a), x, rows * cols)
    _ = dev_qr_r_run(x, factor, rows, cols)
    _ = dev_to_lent_run(factor, _there(r), cols * cols)
    pool_free(x)
    pool_free(factor)


def _matmul_case(m: Int, n: Int, k: Int, op: Int) raises:
    var a = _fill(m * k, 1 + op)
    var b = _fill(n * k, 5 + op)
    var host_in = List[Float32](length=m * n, fill=0.0)
    var host_col = List[Float32](length=m * n, fill=0.0)
    _ = gemm_native_gpu(Int(host_in.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), [m, n, k, op])
    _ = gemm_native_host(Int(host_col.unsafe_ptr()), Int(a.unsafe_ptr()), Int(b.unsafe_ptr()), [m, n, k, op])
    var ctx = process_ctx[_CTX]()
    var ha = _put(ctx, a)
    var hb = _put(ctx, b)
    var hc = train_dev_alloc(ctx, m * n)
    _lent(LIN_OP_GEMM, [hc, ha, hb], [m, n, k, op])
    var dev = _get(ctx, hc, m * n)
    var label = "matmul m=" + String(m) + " n=" + String(n) + " k=" + String(k) + " op=" + String(op)
    _same(label + " device == host-input", dev, host_in)
    _same(label + " device == host column", dev, host_col)
    train_dev_free(ctx, ha)
    train_dev_free(ctx, hb)
    train_dev_free(ctx, hc)


def test_matmul_device_arrays() raises:
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    # NN, NT and TN; a square, a tall and a ragged shape (every op's operand layout is the row-major one of
    # matmul's table: NN a (m, k) b (k, n); NT b (n, k); TN a (k, m)).
    _matmul_case(5, 7, 3, OP_NN)
    _matmul_case(9, 4, 11, OP_NT)
    _matmul_case(6, 6, 6, OP_TN)
    _matmul_case(33, 17, 65, OP_NN)


def _put_typed[T: DType](ctx: DeviceContext, v: List[Scalar[T]]) raises -> Int:
    var nbytes = len(v) * size_of[T]()
    var h = train_dev_alloc(ctx, train_dev_words(len(v), size_of[T]()))
    train_dev_put_bytes(ctx, h, Int(v.unsafe_ptr()), nbytes)
    return h


def _get_typed[T: DType](ctx: DeviceContext, h: Int, n: Int) raises -> List[Scalar[T]]:
    var out = List[Scalar[T]](length=n, fill=Scalar[T](0))
    train_dev_get_bytes(ctx, h, Int(out.unsafe_ptr()), n * size_of[T]())
    return out^


def _same_typed[T: DType](label: String, a: List[Scalar[T]], b: List[Scalar[T]]) raises:
    if len(a) != len(b):
        raise Error(label + ": lengths differ")
    for i in range(len(a)):  # small-loop: a small result
        if a[i] != b[i]:
            raise Error(label + ": element " + String(i) + " differs")


def test_bf16_conversions_device_arrays() raises:
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    var n = 77
    var x = _fill(n, 3)
    var bits_gpu = List[UInt16](length=n, fill=0)
    var bits_host = List[UInt16](length=n, fill=0)
    _ = to_bf16_gpu(Int(bits_gpu.unsafe_ptr()), Int(x.unsafe_ptr()), [n])
    _ = to_bf16_host(Int(bits_host.unsafe_ptr()), Int(x.unsafe_ptr()), [n])
    var ctx = process_ctx[_CTX]()
    var hx = _put(ctx, x)
    var hbits = train_dev_alloc(ctx, train_dev_words(n, 2))
    _lent(LIN_OP_TO_BF16, [hbits, hx], [n])
    var bits_dev = _get_typed[DType.uint16](ctx, hbits, n)
    _same_typed[DType.uint16]("to_bf16 device == host-input", bits_dev, bits_gpu)
    _same_typed[DType.uint16]("to_bf16 device == host column", bits_dev, bits_host)
    var wide_gpu = List[Float32](length=n, fill=0.0)
    var wide_host = List[Float32](length=n, fill=0.0)
    _ = from_bf16_gpu(Int(wide_gpu.unsafe_ptr()), Int(bits_gpu.unsafe_ptr()), [n])
    _ = from_bf16_host(Int(wide_host.unsafe_ptr()), Int(bits_gpu.unsafe_ptr()), [n])
    var hw = train_dev_alloc(ctx, n)
    _lent(LIN_OP_FROM_BF16, [hw, hbits], [n])
    var wide_dev = _get(ctx, hw, n)
    _same("from_bf16 device == host-input", wide_dev, wide_gpu)
    _same("from_bf16 device == host column", wide_dev, wide_host)
    # matmul_bf16: a float32 (and a as bits), b bits, OP_NT
    var m = 6
    var k = n // 7
    var nn = 7
    var a = _fill(m * k, 9)
    var c_gpu = List[Float32](length=m * nn, fill=0.0)
    var c_host = List[Float32](length=m * nn, fill=0.0)
    _ = gemm_bf16_gpu(Int(c_gpu.unsafe_ptr()), Int(a.unsafe_ptr()), Int(bits_gpu.unsafe_ptr()), [m, nn, k, OP_NT, 0])
    _ = gemm_bf16_host(Int(c_host.unsafe_ptr()), Int(a.unsafe_ptr()), Int(bits_gpu.unsafe_ptr()), [m, nn, k, OP_NT, 0])
    _ = bits_gpu^
    var ha = _put(ctx, a)
    var hc = train_dev_alloc(ctx, m * nn)
    _lent(LIN_OP_GEMM_BF16, [hc, ha, hbits], [m, nn, k, OP_NT, 0])
    var c_dev = _get(ctx, hc, m * nn)
    _same("matmul_bf16 device == host-input", c_dev, c_gpu)
    _same("matmul_bf16 device == host column", c_dev, c_host)
    for h in [hx, hbits, hw, ha, hc]:  # small-loop: the fixture's handles
        train_dev_free(ctx, h)


def test_mx_device_arrays() raises:
    """The block-scaled FP8 and FP4 conversions (gemm/mx_cells.mojo): lent arrays, host addresses and the host column give
    the same bytes, over arbitrary words (NaN, infinities, subnormals) and words close in size, in rows of 77 (two blocks
    and a short one, an odd row)."""
    var rows = 6
    var cols = 77
    var x = List[Float32](capacity=rows * cols)
    var state = UInt32(20261226)
    for i in range(rows * cols):  # small-loop: a small fixture
        state = state * 1664525 + 1013904223
        var word = state ^ (state >> 13)
        if i >= rows * cols // 2:
            word = (word & 0x80780000) | ((100 + ((word >> 25) % 12)) << 23)  # few fraction bits: ties
        # a NaN in a full block, one in a short block, and an infinity alone in a short block
        if i == 40 or i == cols + 70:
            word = UInt32(0x7FC00001)
        elif i == 3 * cols - 1:
            word = UInt32(0xFF800000)
        x.append(bitcast[DType.float32](word))
    var ctx = process_ctx[_CTX]()
    for element in [MX_E4M3, MX_E5M2, MX_E2M1]:  # small-loop: the three formats
        var label = "mx element " + String(element)
        var code_count = rows * mx_code_bytes(element, cols)
        var scale_count = rows * mx_blocks(cols)
        var params: List[Int] = [rows, cols, element]
        var pack_params: List[Int] = [rows, cols, element, 1]
        var codes_gpu = List[UInt8](length=code_count, fill=0)
        var codes_host = List[UInt8](length=code_count, fill=0)
        var scales_gpu = List[UInt8](length=scale_count, fill=0)
        var scales_host = List[UInt8](length=scale_count, fill=0)
        # the overflow method of the 8-bit elements first, then the saturate method, whose bytes the rest reads
        for saturate in range(1 if element == MX_E2M1 else 0, 2):  # small-loop: the two methods
            pack_params[3] = saturate
            var which = label + " saturate " + String(saturate)
            _ = mx_pack_gpu([Int(codes_gpu.unsafe_ptr()), Int(scales_gpu.unsafe_ptr()), Int(x.unsafe_ptr())], pack_params)
            _ = mx_pack_host([Int(codes_host.unsafe_ptr()), Int(scales_host.unsafe_ptr()), Int(x.unsafe_ptr())],
                             pack_params)
            _same_typed[DType.uint8](which + " codes host-input == host column", codes_gpu, codes_host)
            _same_typed[DType.uint8](which + " scales host-input == host column", scales_gpu, scales_host)
        var hx = _put(ctx, x)
        var hc = train_dev_alloc(ctx, train_dev_words(code_count, 1))
        var hs = train_dev_alloc(ctx, train_dev_words(scale_count, 1))
        _lent(LIN_OP_TO_MX, [hc, hs, hx], pack_params)
        _same_typed[DType.uint8](label + " codes device == host column", _get_typed[DType.uint8](ctx, hc, code_count),
                                 codes_host)
        _same_typed[DType.uint8](label + " scales device == host column", _get_typed[DType.uint8](ctx, hs, scale_count),
                                 scales_host)
        var wide_gpu = List[Float32](length=rows * cols, fill=0.0)
        var wide_host = List[Float32](length=rows * cols, fill=0.0)
        _ = mx_unpack_gpu([Int(wide_gpu.unsafe_ptr()), Int(codes_host.unsafe_ptr()), Int(scales_host.unsafe_ptr())], params)
        _ = mx_unpack_host([Int(wide_host.unsafe_ptr()), Int(codes_host.unsafe_ptr()), Int(scales_host.unsafe_ptr())],
                           params)
        _same(label + " values host-input == host column", wide_gpu, wide_host)
        var hw = train_dev_alloc(ctx, rows * cols)
        _lent(LIN_OP_FROM_MX, [hw, hc, hs], params)
        _same(label + " values device == host column", _get(ctx, hw, rows * cols), wide_host)
        _ = len(codes_host)  # read through their addresses above
        _ = len(scales_host)
        for h in [hx, hc, hs, hw]:  # small-loop: the fixture's handles
            train_dev_free(ctx, h)
    _ = len(x)


def test_int8_device_arrays() raises:
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    var m = 5
    var n = 4
    var k = 19
    var a = _fill(m * k, 21)
    var b = _fill(n * k, 22)
    var qa_g = List[Int8](length=m * k, fill=0)
    var ea_g = List[Int32](length=m, fill=0)
    var qa_h = List[Int8](length=m * k, fill=0)
    var ea_h = List[Int32](length=m, fill=0)
    var qb_g = List[Int8](length=n * k, fill=0)
    var eb_g = List[Int32](length=n, fill=0)
    _ = quantize_int8_gpu(Int(qa_g.unsafe_ptr()), Int(ea_g.unsafe_ptr()), Int(a.unsafe_ptr()), [m, k])
    _ = quantize_int8_host(Int(qa_h.unsafe_ptr()), Int(ea_h.unsafe_ptr()), Int(a.unsafe_ptr()), [m, k])
    _ = quantize_int8_gpu(Int(qb_g.unsafe_ptr()), Int(eb_g.unsafe_ptr()), Int(b.unsafe_ptr()), [n, k])
    var ctx = process_ctx[_CTX]()
    var ha = _put(ctx, a)
    var hb = _put(ctx, b)
    var hqa = train_dev_alloc(ctx, train_dev_words(m * k, 1))
    var hea = train_dev_alloc(ctx, m)
    var hqb = train_dev_alloc(ctx, train_dev_words(n * k, 1))
    var heb = train_dev_alloc(ctx, n)
    _lent(LIN_OP_QUANTIZE_INT8, [hqa, hea, ha], [m, k])
    _lent(LIN_OP_QUANTIZE_INT8, [hqb, heb, hb], [n, k])
    var qa_d = _get_typed[DType.int8](ctx, hqa, m * k)
    var ea_d = _get_typed[DType.int32](ctx, hea, m)
    _same_typed[DType.int8]("quantize_int8 codes device == host-input", qa_d, qa_g)
    _same_typed[DType.int8]("quantize_int8 codes device == host column", qa_d, qa_h)
    _same_typed[DType.int32]("quantize_int8 exponents device == host-input", ea_d, ea_g)
    _same_typed[DType.int32]("quantize_int8 exponents device == host column", ea_d, ea_h)
    var y_g = List[Float32](length=m * k, fill=0.0)
    var y_h = List[Float32](length=m * k, fill=0.0)
    _ = dequantize_int8_gpu(Int(y_g.unsafe_ptr()), Int(qa_g.unsafe_ptr()), Int(ea_g.unsafe_ptr()), [m, k])
    _ = dequantize_int8_host(Int(y_h.unsafe_ptr()), Int(qa_g.unsafe_ptr()), Int(ea_g.unsafe_ptr()), [m, k])
    var hy = train_dev_alloc(ctx, m * k)
    _lent(LIN_OP_DEQUANTIZE_INT8, [hy, hqa, hea], [m, k])
    var y_d = _get(ctx, hy, m * k)
    _same("dequantize_int8 device == host-input", y_d, y_g)
    _same("dequantize_int8 device == host column", y_d, y_h)
    var c_g = List[Float32](length=m * n, fill=0.0)
    var c_h = List[Float32](length=m * n, fill=0.0)
    _ = gemm_int8_gpu(Int(c_g.unsafe_ptr()), Int(qa_g.unsafe_ptr()), Int(ea_g.unsafe_ptr()), Int(qb_g.unsafe_ptr()),
                      Int(eb_g.unsafe_ptr()), [m, n, k])
    _ = gemm_int8_host(Int(c_h.unsafe_ptr()), Int(qa_g.unsafe_ptr()), Int(ea_g.unsafe_ptr()), Int(qb_g.unsafe_ptr()),
                       Int(eb_g.unsafe_ptr()), [m, n, k])
    _ = ea_g^
    _ = eb_g^
    _ = qb_g^
    var hc = train_dev_alloc(ctx, m * n)
    _lent(LIN_OP_GEMM_INT8, [hc, hqa, hea, hqb, heb], [m, n, k])
    var c_d = _get(ctx, hc, m * n)
    _same("matmul_int8 device == host-input", c_d, c_g)
    _same("matmul_int8 device == host column", c_d, c_h)
    # a typed upload and download move exactly the elements' bytes (an odd int8 count: the word padding never moves)
    var hq = _put_typed[DType.int8](ctx, qa_g)
    _same_typed[DType.int8]("int8 bytes round trip", _get_typed[DType.int8](ctx, hq, m * k), qa_g)
    for h in [ha, hb, hqa, hea, hqb, heb, hy, hc, hq]:  # small-loop: the fixture's handles
        train_dev_free(ctx, h)


def _a(v: List[Int8]) -> Int:
    return Int(v.unsafe_ptr())


def _ai(v: List[Int32]) -> Int:
    return Int(v.unsafe_ptr())


def test_int15_device_arrays() raises:
    """lane vdf-linalg5: quantize_int15, dequantize_int15 and matmul_int15 on pool handles == the host-address GPU
    entry == the host column."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    var m = 6
    var n = 5
    var k = 23
    var a = _fill(m * k, 31)
    var b = _fill(n * k, 32)
    var ah_g = List[Int8](length=m * k, fill=0)
    var al_g = List[Int8](length=m * k, fill=0)
    var ea_g = List[Int32](length=m, fill=0)
    var ah_h = List[Int8](length=m * k, fill=0)
    var al_h = List[Int8](length=m * k, fill=0)
    var ea_h = List[Int32](length=m, fill=0)
    var bh_g = List[Int8](length=n * k, fill=0)
    var bl_g = List[Int8](length=n * k, fill=0)
    var eb_g = List[Int32](length=n, fill=0)
    _ = quantize_int15_gpu([_a(ah_g), _a(al_g), _ai(ea_g), Int(a.unsafe_ptr())], [m, k])
    _ = quantize_int15_host([_a(ah_h), _a(al_h), _ai(ea_h), Int(a.unsafe_ptr())], [m, k])
    _ = quantize_int15_gpu([_a(bh_g), _a(bl_g), _ai(eb_g), Int(b.unsafe_ptr())], [n, k])
    var ctx = process_ctx[_CTX]()
    var ha = _put(ctx, a)
    var hb = _put(ctx, b)
    var hah = train_dev_alloc(ctx, train_dev_words(m * k, 1))
    var hal = train_dev_alloc(ctx, train_dev_words(m * k, 1))
    var hea = train_dev_alloc(ctx, m)
    var hbh = train_dev_alloc(ctx, train_dev_words(n * k, 1))
    var hbl = train_dev_alloc(ctx, train_dev_words(n * k, 1))
    var heb = train_dev_alloc(ctx, n)
    _lent(LIN_OP_QUANTIZE_INT15, [hah, hal, hea, ha], [m, k])
    _lent(LIN_OP_QUANTIZE_INT15, [hbh, hbl, heb, hb], [n, k])
    var ah_d = _get_typed[DType.int8](ctx, hah, m * k)
    var al_d = _get_typed[DType.int8](ctx, hal, m * k)
    var ea_d = _get_typed[DType.int32](ctx, hea, m)
    _same_typed[DType.int8]("quantize_int15 hi device == host-input", ah_d, ah_g)
    _same_typed[DType.int8]("quantize_int15 hi device == host column", ah_d, ah_h)
    _same_typed[DType.int8]("quantize_int15 lo device == host-input", al_d, al_g)
    _same_typed[DType.int8]("quantize_int15 lo device == host column", al_d, al_h)
    _same_typed[DType.int32]("quantize_int15 exponents device == host-input", ea_d, ea_g)
    _same_typed[DType.int32]("quantize_int15 exponents device == host column", ea_d, ea_h)
    var y_g = List[Float32](length=m * k, fill=0.0)
    var y_h = List[Float32](length=m * k, fill=0.0)
    _ = dequantize_int15_gpu([Int(y_g.unsafe_ptr()), _a(ah_g), _a(al_g), _ai(ea_g)], [m, k])
    _ = dequantize_int15_host([Int(y_h.unsafe_ptr()), _a(ah_g), _a(al_g), _ai(ea_g)], [m, k])
    var hy = train_dev_alloc(ctx, m * k)
    _lent(LIN_OP_DEQUANTIZE_INT15, [hy, hah, hal, hea], [m, k])
    var y_d = _get(ctx, hy, m * k)
    _same("dequantize_int15 device == host-input", y_d, y_g)
    _same("dequantize_int15 device == host column", y_d, y_h)
    var c_g = List[Float32](length=m * n, fill=0.0)
    var c_h = List[Float32](length=m * n, fill=0.0)
    _ = gemm_int15_gpu([Int(c_g.unsafe_ptr()), _a(ah_g), _a(al_g), _ai(ea_g), _a(bh_g), _a(bl_g), _ai(eb_g)], [m, n, k])
    _ = gemm_int15_host([Int(c_h.unsafe_ptr()), _a(ah_g), _a(al_g), _ai(ea_g), _a(bh_g), _a(bl_g), _ai(eb_g)], [m, n, k])
    _ = ah_g^
    _ = al_g^
    _ = bh_g^
    _ = bl_g^
    _ = ea_g^
    _ = eb_g^
    var hc = train_dev_alloc(ctx, m * n)
    _lent(LIN_OP_GEMM_INT15, [hc, hah, hal, hea, hbh, hbl, heb], [m, n, k])
    var c_d = _get(ctx, hc, m * n)
    _same("matmul_int15 device == host-input", c_d, c_g)
    _same("matmul_int15 device == host column", c_d, c_h)
    for h in [ha, hb, hah, hal, hea, hbh, hbl, heb, hy, hc]:  # small-loop: the fixture's handles
        train_dev_free(ctx, h)


def test_from_f16_device_arrays() raises:
    """lane vdf-linalg5: from_f16 on pool handles == the host-address GPU entry == the host column (normals,
    subnormals, zeros, infinities and a NaN among the bit patterns)."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    var n = 41
    var bits = List[UInt16](length=n, fill=0)
    for i in range(n):  # small-loop: a small fixture
        bits[i] = UInt16((i * 1597 + 7) % 65536)
    bits[0] = 0x0000
    bits[1] = 0x8000
    bits[2] = 0x7C00
    bits[3] = 0xFC00
    bits[4] = 0x7E00
    bits[5] = 0x0001
    var w_g = List[Float32](length=n, fill=0.0)
    var w_h = List[Float32](length=n, fill=0.0)
    _ = from_f16_gpu(Int(w_g.unsafe_ptr()), Int(bits.unsafe_ptr()), [n])
    _ = from_f16_host(Int(w_h.unsafe_ptr()), Int(bits.unsafe_ptr()), [n])
    var ctx = process_ctx[_CTX]()
    var hbits = _put_typed[DType.uint16](ctx, bits)
    var hw = train_dev_alloc(ctx, n)
    _lent(LIN_OP_FROM_F16, [hw, hbits], [n])
    var w_d = _get(ctx, hw, n)
    _same("from_f16 device == host-input", w_d, w_g)
    _same("from_f16 device == host column", w_d, w_h)
    train_dev_free(ctx, hbits)
    train_dev_free(ctx, hw)


def _svdvals_case(rows: Int, cols: Int) raises:
    """svdvals of a rows x cols operand (tall, or wide: the entry transposes on the device)."""
    var a = _fill(rows * cols, rows + 3 * cols)
    var wide = rows < cols
    var n_rows = cols if wide else rows
    var n_cols = rows if wide else cols
    var s_g = List[Float32](length=n_cols, fill=0.0)
    var s_h = List[Float32](length=n_cols, fill=0.0)
    svdvals_device_at_into(Int(a.unsafe_ptr()), n_rows, n_cols, wide, f32_ptr(Int(s_g.unsafe_ptr())))
    svdvals_host_at_run(Int(a.unsafe_ptr()), n_rows, n_cols, wide, f32_ptr(Int(s_h.unsafe_ptr())))
    var ctx = process_ctx[_CTX]()
    var ha = _put(ctx, a)
    var hs = train_dev_alloc(ctx, n_cols)
    _svdvals_lent(ha, hs, n_rows, n_cols, wide)
    var s_d = _get(ctx, hs, n_cols)
    var label = "svdvals " + String(rows) + "x" + String(cols)
    _same(label + " device == host-input", s_d, s_g)
    _same(label + " device == host column", s_d, s_h)
    # the caller's device array is not destroyed (the entry factors a device copy)
    _same(label + " operand kept", _get(ctx, ha, rows * cols), a)
    train_dev_free(ctx, ha)
    train_dev_free(ctx, hs)


def test_svdvals_device_arrays() raises:
    """lane vdf-linalg5: svdvals on pool handles == the host-address GPU entry == the host column."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    _svdvals_case(9, 4)
    _svdvals_case(5, 5)
    _svdvals_case(3, 8)


def test_qr_r_device_arrays() raises:
    """lane vdf-linalg5: qr(mode='r') of a tall operand on pool handles == the GPU entry == the host column."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    var rows = 11
    var cols = 4
    var a = _fill(rows * cols, 17)
    var r_g = List[Float32](length=cols * cols, fill=0.0)
    var r_h = List[Float32](length=cols * cols, fill=0.0)
    qr_r_device_into(a, rows, cols, f32_ptr(Int(r_g.unsafe_ptr())))
    qr_r_host_run(a, rows, cols, f32_ptr(Int(r_h.unsafe_ptr())))
    var ctx = process_ctx[_CTX]()
    var ha = _put(ctx, a)
    var hr = train_dev_alloc(ctx, cols * cols)
    _qr_r_lent(ha, hr, rows, cols)
    var r_d = _get(ctx, hr, cols * cols)
    _same("qr_r device == host-input", r_d, r_g)
    _same("qr_r device == host column", r_d, r_h)
    _same("qr_r operand kept", _get(ctx, ha, rows * cols), a)
    train_dev_free(ctx, ha)
    train_dev_free(ctx, hr)


def test_copy_device_arrays() raises:
    """An answer that is its input (core/device_lent.mojo `device_words_copy`) has the same words in memory of its own;
    writing the copy leaves the source unchanged (no aliasing)."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        return
    var a = _fill(37, 5)
    var ctx = process_ctx[_CTX]()
    var ha = _put(ctx, a)
    var hc = train_dev_alloc(ctx, 37)
    if hc == ha:
        raise Error("copy: the copy must be a fresh handle")
    device_words_copy(sequence_ctx(), _there(hc), _there(ha), 37)
    _same("copy == source", _get(ctx, hc, 37), a)
    var zeros = List[Float32](length=37, fill=0.0)
    train_dev_put(ctx, hc, _fp(zeros), 37)
    _ = zeros^  # keep-alive: an address helper's argument (LASTUSE helpers)
    _same("source unchanged after writing the copy", _get(ctx, ha, 37), a)
    train_dev_free(ctx, ha)
    train_dev_free(ctx, hc)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
