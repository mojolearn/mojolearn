# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FP8 OPERANDS OF A MATRIX PRODUCT on a GPU column (lane w950, 2026-12-26): the product and the two conversions of the
table mojolearn.fp8.functions.v1 (gemm/fp8_fn_entry.mojo), the device twin of gemm/host/fp8_host.mojo over the same
body, gemm/fp8_cells.mojo, which has the definition.

THE PRODUCT is one launch, one thread a cell of C (the float32 profile's flat plan: gemm/checks/gemm_identical.mojo
`identical_gemm_flat_kernel`). Each thread decodes the elements of its row of op(A) and its column of op(B) as it loads
them: no float32 image of an operand exists on the device, and nothing comes to the host. The kinds of the two operands
(MX_E4M3, MX_E5M2, FP8_F32) and their storage types are compile-time parameters of the kernel, chosen once a call; the two
scale bytes are words of the launch. A float32 operand is read as uint32 words, so no load can flush a subnormal before
the body's own flush.

TO PACK is five launches and no host step between them: three levels of the tensor's largest magnitude (a thread folds
a run of FP8_RUN words; a maximum is exact and has no order), one thread for the scale byte, then one thread a run of
FP8_PACK_RUN elements, which reads the scale word once. The scale word comes to the host with the call's one wait: it is
an integer of the answer. TO UNPACK is one launch, one thread an element.

WHERE THE WORDS LIE: bit k of `there` says address k of the request is device memory on this family's queue, the
session's (core/session_queue.mojo; core/device_lent.mojo has the steps): such an operand is read where it lies and such
an answer is written where it stays. State: none."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F32, MEMBER_U8
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from gemm.checks.gemm_fold import contract_partition
from gemm.fp8_cells import (
    FP8_F32, fp8_cell, fp8_convert_check, fp8_gemm_check, fp8_largest, fp8_pack_word, fp8_scale, fp8_strides,
)
from gemm.mx_cells import MX_E4M3, MX_E5M2, mx_limit, mx_unpack_value

comptime FP8_TPB = 256
#: words a thread of a level of the largest magnitude folds. Three levels reach one word from 2^30 elements (the
#: request's bound, gemm/mx_cells.mojo MX_MAX_COUNT): 2^30 / 1024 / 1024 / 1024 <= 1
comptime FP8_RUN = 1024
#: elements a thread of the pack writes: it reads the scale word once
comptime FP8_PACK_RUN = 32

comptime _U8 = MutPointer[UInt8, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def fp8_gemm_kernel[KA: Int, KB: Int, TA: DType, TB: DType](
    c: _U32,
    a: MutPointer[Scalar[TA], MutAnyOrigin],
    b: MutPointer[Scalar[TB], MutAnyOrigin],
    m_in: Int32,
    n_in: Int32,
    k_in: Int32,
    leaf_in: Int32,
    leaves_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
    a_scale: UInt32,
    b_scale: UInt32,
):
    """Cell (i, j) of C: one thread a cell. `leaf_in`, `leaves_in`: `contract_partition(k)`, from nowhere else."""
    var cell = _gid()
    var n = Int(n_in)
    if cell >= Int(m_in) * n:
        return
    var i = cell // n
    var j = cell - i * n
    c.unsafe_store(
        cell,
        bitcast[DType.uint32](
            fp8_cell[KA, KB](
                a, b, a_scale, b_scale, i * Int(a_si_in), Int(a_sp_in), j * Int(b_sj_in), Int(b_sp_in), Int(k_in),
                Int(leaf_in), Int(leaves_in),
            )
        ),
    )


def fp8_largest_kernel(dst: _U32, src: _U32, count_in: Int32):
    """Word r of `dst`: the largest finite magnitude of run r of the `count_in` words of `src`."""
    var first = _gid() * FP8_RUN
    var count = Int(count_in)
    if first >= count:
        return
    dst.unsafe_store(first // FP8_RUN, fp8_largest(src, first, min(FP8_RUN, count - first)))


def fp8_scale_kernel[ELEMENT: Int](scale: _U32, top: _U32):
    """The tensor's scale byte from its largest finite magnitude: one thread."""
    if _gid() == 0:
        scale.unsafe_store(0, fp8_scale[ELEMENT](top.unsafe_load(0)))


def fp8_pack_kernel[ELEMENT: Int](codes: _U8, x: _U32, scale: _U32, count_in: Int32, limit: UInt32):
    """Run t of the tensor's elements: one thread a run, the scale word read once."""
    var first = _gid() * FP8_PACK_RUN
    var count = Int(count_in)
    if first >= count:
        return
    var s = scale.unsafe_load(0)
    for i in range(first, min(first + FP8_PACK_RUN, count)):
        codes.unsafe_store(i, fp8_pack_word[ELEMENT](x.unsafe_load(i), s, limit).cast[DType.uint8]())


def fp8_unpack_kernel[ELEMENT: Int](values: _U32, codes: _U8, count_in: Int32, scale: UInt32):
    """Element i of the tensor: one thread an element."""
    var i = _gid()
    if i >= Int(count_in):
        return
    values.unsafe_store(i, mx_unpack_value[ELEMENT](codes.unsafe_load(i).cast[DType.uint32](), scale))


@always_inline
def _blocks(threads: Int) -> Int:
    return (threads + FP8_TPB - 1) // FP8_TPB


def _gemm_run[KA: Int, KB: Int, TA: DType, TB: DType](a: List[Int], p: List[Int], there: Int) raises:
    """The product with both operands' kinds known at compile time: the operands where they lie or uploaded once, the
    launch, the product where it stays or downloaded once, one wait."""
    var m = p[0]
    var n = p[1]
    var k = p[2]
    var cells = m * n
    var partition = contract_partition(k)
    var strides = fp8_strides(p[3], m, n, k)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var left = lent_words[TA](ctx, a[1], m * k, there & 2 != 0)
    var right = lent_words[TB](ctx, a[2], n * k, there & 4 != 0)
    var product = answer_words[DType.uint32](ctx, a[0], cells, there & 1 != 0)
    ctx.enqueue_function[fp8_gemm_kernel[KA, KB, TA, TB]](
        product.unsafe_ptr(), left.unsafe_ptr(), right.unsafe_ptr(), Int32(m), Int32(n), Int32(k),
        Int32(partition[0]), Int32(partition[1]), Int32(strides[0]), Int32(strides[1]), Int32(strides[2]),
        Int32(strides[3]), UInt32(p[6]), UInt32(p[7]),
        grid_dim=(_blocks(cells), 1, 1),
        block_dim=(FP8_TPB, 1, 1),
    )
    answer_land[DType.uint32](ctx, product, a[0], cells, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = left^
    _ = right^
    _ = product^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()


def _gemm_right[KA: Int, TA: DType](a: List[Int], p: List[Int], there: Int) raises:
    """The right operand's kind, chosen once a call."""
    if p[5] == MX_E4M3:
        _gemm_run[KA, MX_E4M3, TA, DType.uint8](a, p, there)
    elif p[5] == MX_E5M2:
        _gemm_run[KA, MX_E5M2, TA, DType.uint8](a, p, there)
    else:
        comptime if KA != FP8_F32:  # (two float32 operands were refused by `fp8_gemm_check`)
            _gemm_run[KA, FP8_F32, TA, DType.uint32](a, p, there)


def fp8_gemm_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """The product: addresses (c, a, b), params (m, n, k, op, a kind, b kind, a scale, b scale); returns the cells.
    `there`: module note."""
    fp8_gemm_check("matmul_fp8", a, p)
    if p[4] == MX_E4M3:
        _gemm_right[MX_E4M3, DType.uint8](a, p, there)
    elif p[4] == MX_E5M2:
        _gemm_right[MX_E5M2, DType.uint8](a, p, there)
    else:
        _gemm_right[FP8_F32, DType.uint32](a, p, there)
    return p[0] * p[1]


def _pack_run[ELEMENT: Int](a: List[Int], count: Int, saturate: Bool, there: Int) raises:
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var x = lent_words[DType.uint32](ctx, a[2], count, there & 4 != 0)
    var codes = answer_words[DType.uint8](ctx, a[0], count, there & 1 != 0)
    var first_count = (count + FP8_RUN - 1) // FP8_RUN
    var second_count = (first_count + FP8_RUN - 1) // FP8_RUN
    var first = ctx.enqueue_create_buffer[DType.uint32](first_count)
    var second = ctx.enqueue_create_buffer[DType.uint32](second_count)
    var top = ctx.enqueue_create_buffer[DType.uint32](1)
    var scale = ctx.enqueue_create_buffer[DType.uint32](1)
    ctx.enqueue_function[fp8_largest_kernel](
        first.unsafe_ptr(), x.unsafe_ptr(), Int32(count),
        grid_dim=(_blocks(first_count), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    ctx.enqueue_function[fp8_largest_kernel](
        second.unsafe_ptr(), first.unsafe_ptr(), Int32(first_count),
        grid_dim=(_blocks(second_count), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    # (second_count is at most FP8_RUN: one run, one word)
    ctx.enqueue_function[fp8_largest_kernel](
        top.unsafe_ptr(), second.unsafe_ptr(), Int32(second_count), grid_dim=(1, 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    ctx.enqueue_function[fp8_scale_kernel[ELEMENT]](
        scale.unsafe_ptr(), top.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    var runs = (count + FP8_PACK_RUN - 1) // FP8_PACK_RUN
    ctx.enqueue_function[fp8_pack_kernel[ELEMENT]](
        codes.unsafe_ptr(), x.unsafe_ptr(), scale.unsafe_ptr(), Int32(count), UInt32(mx_limit(ELEMENT, saturate)),
        grid_dim=(_blocks(runs), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    answer_land[DType.uint8](ctx, codes, a[0], count, there & 1 != 0, MEMBER_U8)
    # the scale byte is an integer of the answer: one word to the host, with the call's wait
    answer_land[DType.uint32](ctx, scale, a[1], 1, False, MEMBER_U8)
    ctx.synchronize()
    _ = x^
    _ = codes^
    _ = first^
    _ = second^
    _ = top^
    _ = scale^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()


def fp8_pack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To pack: addresses (codes, scale, x), params (count, element, saturate); the scale is one uint32 word of the host,
    never device memory. Returns the element count. `there`: module note."""
    fp8_convert_check("to_fp8", a, p, True)
    if there & 2 != 0:
        raise Error("RuntimeError: mojolearn core: to_fp8's scale is an integer of the host")
    if p[1] == MX_E4M3:
        _pack_run[MX_E4M3](a, p[0], p[2] != 0, there)
    else:
        _pack_run[MX_E5M2](a, p[0], p[2] != 0, there)
    return p[0]


def _unpack_run[ELEMENT: Int](a: List[Int], count: Int, scale: Int, there: Int) raises:
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var codes = lent_words[DType.uint8](ctx, a[1], count, there & 2 != 0)
    var values = answer_words[DType.uint32](ctx, a[0], count, there & 1 != 0)
    ctx.enqueue_function[fp8_unpack_kernel[ELEMENT]](
        values.unsafe_ptr(), codes.unsafe_ptr(), Int32(count), UInt32(scale),
        grid_dim=(_blocks(count), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    answer_land[DType.uint32](ctx, values, a[0], count, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = codes^
    _ = values^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()


def fp8_unpack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To unpack: addresses (values, codes), params (count, element, scale); returns the element count. `there`: module
    note."""
    fp8_convert_check("from_fp8", a, p, False)
    if p[1] == MX_E4M3:
        _unpack_run[MX_E4M3](a, p[0], p[2], there)
    else:
        _unpack_run[MX_E5M2](a, p[0], p[2], there)
    return p[0]
