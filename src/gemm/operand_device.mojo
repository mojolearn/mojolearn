# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""REDUCED OPERANDS OF A MATRIX PRODUCT on a GPU column (lane w950, 2026-12-26, FP8; lane w970, 2026-12-27, every format):
the products and the two conversions of the table mojolearn.fp8.functions.v1 (gemm/operand_fn_entry.mojo), the device twin
of gemm/host/operand_host.mojo over the same body, gemm/operand_cells.mojo, which has the definition.

THE PRODUCT is one launch, one thread a cell of C (the float32 profile's flat plan: gemm/checks/gemm_identical.mojo
`identical_gemm_flat_kernel`); on the Apple column a very large one is several, with a wait between two, because macOS
ends a launch that holds the GPU for seconds (gemm/launch_slices.mojo). Each thread decodes the elements of its row of op(A) and its column of op(B) as it loads
them: no float32 image of an operand exists on the device, and nothing comes to the host. The kinds of the two operands
(MX_E4M3, MX_E5M2, FP8_F32) and their storage types are compile-time parameters of the kernel, chosen once a call. A
float32 operand is read as uint32 words, so no load can flush a subnormal before the body's own flush.

THE SCALES ARE DEVICE WORDS: the kernel reads each operand's scale byte from word 0 of a one-word buffer, once a thread,
before its loops. A pack's scale is such a word (`operand_pack_enqueue` leaves it on the device), so a pack and the products
of what it packed are enqueued one after the other with no wait between them and no word brought to the host: what a
training step needs (~/mojolearn-evidence/w950/PHASE2_INTERFACE.md). A scale that the host holds is uploaded, one word.
`operand_gemm_enqueue` takes the four strides of the float32 contract's section 3 themselves, so a caller that reads an
operand through a view (the tape's transposes) passes its strides and copies nothing.

TO PACK is five launches and no host step between them: three levels of the tensor's largest magnitude (a thread folds
a run of FP8_RUN words; a maximum is exact and has no order), one thread for the scale byte, then one thread a run of
FP8_PACK_RUN elements, which reads the scale word once. TO UNPACK is one launch, one thread an element.

WHERE THE WORDS LIE (the three entries of the table): bit k of `there` says address k of the request is device memory on
this family's queue, the session's (core/session_queue.mojo; core/device_lent.mojo has the steps): such an operand is
read where it lies and such an answer is written where it stays. to_fp8's scale comes to the host with the call's one
wait: it is an integer of the answer. State: none.

THE OTHER OPERAND FORMATS (lane w970, 2026-12-27; gemm/operand_cells.mojo has the table): the pack's kernels take the
kind's scan, scale and codes (a kind without a scale is the pack's launch alone), `operand_gemm_kernel` reads every scaled
floating kind through the same cell, two bfloat16 operands go to linalg.matmul_bf16's own kernel (gemm/bf16_kernel.mojo),
and `operand_int_gemm_kernel` is the exact integer product. `operand_product_native` packs
two float32 arrays by one format's rule and multiplies them: the launches a layer of a multi-layer perceptron with that
operand format enqueues (sequence/operand_mlp_step.mojo).

ROWS OF 4-BIT INTEGERS (linalg.quantize_int4, dequantize_int4, matmul_int4): the pack of each row as a tensor of its own is
three launches (the largest magnitudes of the rows' runs, a thread a row for its exponent, a thread a run for its codes), the
unpack one, and the product is `operand_int_gemm_kernel` with an exponent a row (ROWS), one thread a cell.

ROWS OF BLOCKS (linalg.matmul_mxfp8, matmul_mxfp4): THE product's kernel itself, its two scale buffers the operands' scale
bytes (TS uint8), one thread a cell; a float32 operand is packed before it by gemm/mx_device.mojo's one launch.

AN ARRAY WITH ONE SCALE (linalg.to_fp8, to_fp16, to_fp4 and the way back): the pack above and one unpack kernel, the kind
their parameter; 4-bit codes begin each row on a byte.

NAMES (lane w972, 2026-12-27): what serves every kind is named `operand_*` (`operand_gemm_kernel`, `operand_gemm_enqueue`,
`operand_largest_kernel`, `operand_scale_kernel`, `operand_pack_kernel`, `operand_pack_enqueue`, `operand_first_count`,
`operand_second_count`, `operand_pack_native`, `operand_unpack_native` and `operand_unpack_kernel` were `fp8_*`); a name that
begins with `fp8_` is FP8's own product."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F16, MEMBER_F32, MEMBER_I32, MEMBER_U8
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from gemm.bf16_kernel import bf16_gemm_enqueue
from gemm.checks.gemm_fold import contract_partition
from gemm.launch_slices import SLICE_STEPS_DECODED, SLICE_STEPS_INTEGER, launch_slice_cells
from core.operand_kinds import operand_kind_bits
from gemm.operand_cells import (
    FP8_F32, OPERAND_BF16, OPERAND_I15, OPERAND_I4, OPERAND_I8, fp8_gemm_check, operand_block_cell, operand_code_count,
    operand_convert_check, operand_fold_cell, operand_has_scale, operand_int4_value, operand_int_cell, operand_is_integer,
    operand_largest, operand_limit, operand_pack_run, operand_product_check, operand_row_elements, operand_rows_check,
    operand_scale, operand_scan, operand_strides,
)
from gemm.mx_cells import MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, mx_blocks, mx_unpack_value
from gemm.mx_device import mx_pack_enqueue

comptime FP8_TPB = 256
#: words a thread of a level of the largest magnitude folds. Three levels reach one word from 2^30 elements (the
#: request's bound, gemm/mx_cells.mojo MX_MAX_COUNT): 2^30 / 1024 / 1024 / 1024 <= 1
comptime FP8_RUN = 1024
#: elements a thread of the pack writes: it reads the scale word once
comptime FP8_PACK_RUN = 32

comptime _U8 = MutPointer[UInt8, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]


from core.launch_words import launch_tid as _gid


def operand_gemm_kernel[KA: Int, KB: Int, TA: DType, TB: DType, TS: DType = DType.uint32](
    c: _U32,
    a: MutPointer[Scalar[TA], MutAnyOrigin],
    b: MutPointer[Scalar[TB], MutAnyOrigin],
    a_scale: MutPointer[Scalar[TS], MutAnyOrigin],
    b_scale: MutPointer[Scalar[TS], MutAnyOrigin],
    n_in: Int32,
    k_in: Int32,
    leaf_in: Int32,
    leaves_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
    cell0_in: Int32,
    cell1_in: Int32,
):
    """Cell (i, j) of C, one thread a cell, for the cells `[cell0, cell1)`. `leaf_in`, `leaves_in`:
    `contract_partition(k)`, from nowhere else. Word 0 of `a_scale` and of `b_scale`: the operands' scale bytes (not read
    by the body for a float32 operand). TS uint8: rows by rows of block-scaled codes (gemm/operand_cells.mojo ROWS OF
    BLOCKS): the two are the tensors' scale bytes, one every MX_BLOCK elements of a row, and the steps are 1."""
    var cell = Int(cell0_in) + _gid()
    if cell >= Int(cell1_in):
        return
    var n = Int(n_in)
    var i = cell // n
    var j = cell - i * n
    var value: Float32
    comptime if TS == DType.uint8:
        var across = mx_blocks(Int(k_in))
        value = operand_block_cell[KA, KB](
            a, b, a_scale.unsafe_offset(i * across), b_scale.unsafe_offset(j * across), i * Int(a_si_in),
            j * Int(b_sj_in), Int(k_in), Int(leaf_in), Int(leaves_in),
        )
    else:
        comptime assert TS == DType.uint32, "one scale word a tensor, or the scale bytes of its blocks"
        value = operand_fold_cell[KA, KB](
            a, b, a_scale.unsafe_load(0).cast[DType.uint32](), b_scale.unsafe_load(0).cast[DType.uint32](),
            i * Int(a_si_in), Int(a_sp_in), j * Int(b_sj_in), Int(b_sp_in), Int(k_in), Int(leaf_in), Int(leaves_in),
        )
    c.unsafe_store(cell, bitcast[DType.uint32](value))


def operand_largest_kernel[SCAN: Int](dst: _U32, src: _U32, count_in: Int32):
    """Word r of `dst`: the largest finite magnitude of run r of the `count_in` words of `src`, by the scan SCAN of
    the tensor's kind (gemm/operand_cells.mojo OPERAND_SCAN_*: the 8-bit formats' is OPERAND_SCAN_FINITE)."""
    var first = _gid() * FP8_RUN
    var count = Int(count_in)
    if first >= count:
        return
    dst.unsafe_store(first // FP8_RUN, operand_largest[SCAN](src, first, min(FP8_RUN, count - first)))


def operand_scale_kernel[ELEMENT: Int](scale: _U32, top: _U32):
    """The tensor's scale word from its largest magnitude (`operand_scale`: the 8-bit formats' `operand_scale_byte`): one
    thread."""
    if _gid() == 0:
        scale.unsafe_store(0, operand_scale[ELEMENT](top.unsafe_load(0)))


def operand_pack_kernel[ELEMENT: Int, T: DType](
    codes: MutPointer[Scalar[T], MutAnyOrigin], x: _U32, scale: _U32, count_in: Int32, limit: UInt32
):
    """Run t of the tensor's elements: one thread a run, the scale word read once (never for a kind without one).
    FP8_PACK_RUN is even, so a run of 4-bit codes is whole bytes."""
    var first = _gid() * FP8_PACK_RUN
    var count = Int(count_in)
    if first >= count:
        return
    var s = UInt32(0)
    comptime if operand_has_scale(ELEMENT):
        s = scale.unsafe_load(0)
    operand_pack_run[ELEMENT](codes, x, first, min(first + FP8_PACK_RUN, count), s, limit)


def operand_int_gemm_kernel[KIND: Int, T: DType, ROWS: Bool = False](
    c: _U32,
    a: MutPointer[Scalar[T], MutAnyOrigin],
    b: MutPointer[Scalar[T], MutAnyOrigin],
    a_exponent: _U32,
    b_exponent: _U32,
    n_in: Int32,
    k_in: Int32,
    a_si_in: Int32,
    a_sp_in: Int32,
    b_sp_in: Int32,
    b_sj_in: Int32,
    cell0_in: Int32,
    cell1_in: Int32,
):
    """Cell (i, j) of C for two integer operands of one kind, one thread a cell, for the cells `[cell0, cell1)`: the exact
    integer sum and its rescale (gemm/operand_cells.mojo `operand_int_cell`). Word 0 of `a_exponent` and of `b_exponent`:
    the operands' exponents, as a pack left them; with ROWS word i of the one and word j of the other, a row's each (the
    strides and k then count storage elements, gemm/operand_cells.mojo ROWS OF INTEGER CODES)."""
    var cell = Int(cell0_in) + _gid()
    if cell >= Int(cell1_in):
        return
    var n = Int(n_in)
    var i = cell // n
    var j = cell - i * n
    var left_at = 0
    var right_at = 0
    comptime if ROWS:
        left_at = i
        right_at = j
    c.unsafe_store(
        cell,
        bitcast[DType.uint32](
            operand_int_cell[KIND, ROWS](
                a, b, a_exponent.unsafe_load(left_at), b_exponent.unsafe_load(right_at), i * Int(a_si_in), Int(a_sp_in),
                j * Int(b_sj_in), Int(b_sp_in), Int(k_in),
            )
        ),
    )


def operand_rows_largest_kernel[SCAN: Int](dst: _U32, src: _U32, rows_in: Int32, cols_in: Int32):
    """One thread a run of FP8_RUN words of a row: the largest magnitude of run t of the matrix, its runs counted along the
    rows (`operand_largest_kernel` of each row)."""
    var t = _gid()
    var cols = Int(cols_in)
    var across = (cols + FP8_RUN - 1) // FP8_RUN
    if t >= Int(rows_in) * across:
        return
    var row = t // across
    var first = (t - row * across) * FP8_RUN
    dst.unsafe_store(t, operand_largest[SCAN](src, row * cols + first, min(FP8_RUN, cols - first)))


def operand_rows_scale_kernel[KIND: Int](scales: _U32, tops: _U32, rows_in: Int32, across_in: Int32):
    """One thread a row: its scale word from the largest magnitudes of its `across_in` runs."""
    var row = _gid()
    if row >= Int(rows_in):
        return
    comptime SCAN = operand_scan(KIND)
    var across = Int(across_in)
    scales.unsafe_store(row, operand_scale[KIND](operand_largest[SCAN](tops, row * across, across)))


def operand_rows_pack_kernel[KIND: Int, T: DType, ONE: Bool = False](
    codes: MutPointer[Scalar[T], MutAnyOrigin], x: _U32, scales: _U32, rows_in: Int32, cols_in: Int32, limit: UInt32
):
    """One thread a run of FP8_PACK_RUN elements of a row, at the row's scale word (ONE: at the array's, word 0). A row
    begins on a storage element, and a run of 4-bit codes is whole bytes, as in `operand_pack_kernel`."""
    var t = _gid()
    var cols = Int(cols_in)
    var across = (cols + FP8_PACK_RUN - 1) // FP8_PACK_RUN
    if t >= Int(rows_in) * across:
        return
    var row = t // across
    var first = (t - row * across) * FP8_PACK_RUN
    var scale_at = row
    comptime if ONE:
        scale_at = 0
    operand_pack_run[KIND](
        codes.unsafe_offset(row * operand_code_count(KIND, cols)), x.unsafe_offset(row * cols), first,
        min(first + FP8_PACK_RUN, cols), scales.unsafe_load(scale_at), limit,
    )


def int4_rows_unpack_kernel(values: _U32, codes: _U8, exponents: _U32, count_in: Int32, cols_in: Int32):
    """Element i of the matrix: one thread an element."""
    var i = _gid()
    if i >= Int(count_in):
        return
    var cols = Int(cols_in)
    var row = i // cols
    var col = i - row * cols
    var pair = codes.unsafe_load(row * operand_code_count(OPERAND_I4, cols) + (col >> 1)).cast[DType.uint32]()
    values.unsafe_store(i, bitcast[DType.uint32](operand_int4_value(pair, col & 1, exponents.unsafe_load(row))))


def operand_unpack_kernel[ELEMENT: Int, T: DType](
    values: _U32, codes: MutPointer[Scalar[T], MutAnyOrigin], count_in: Int32, cols_in: Int32, scale: UInt32
):
    """Element i of the array: one thread an element. `cols_in`: the elements of a row, read for 4-bit codes, whose rows begin
    on a byte."""
    var i = _gid()
    if i >= Int(count_in):
        return
    comptime if operand_kind_bits(ELEMENT) == 4:
        var cols = Int(cols_in)
        var row = i // cols
        var col = i - row * cols
        var pair = codes.unsafe_load(row * operand_code_count(ELEMENT, cols) + (col >> 1)).cast[DType.uint32]()
        values.unsafe_store(i, mx_unpack_value[ELEMENT](pair >> UInt32(4 * (col & 1)), scale))
    else:
        values.unsafe_store(i, mx_unpack_value[ELEMENT](codes.unsafe_load(i).cast[DType.uint32](), scale))


@always_inline
def _blocks(threads: Int) -> Int:
    return (threads + FP8_TPB - 1) // FP8_TPB


def operand_gemm_enqueue[KA: Int, KB: Int, TA: DType, TB: DType, TS: DType = DType.uint32](
    ctx: DeviceContext,
    mut product: DeviceBuffer[DType.uint32],
    mut left: DeviceBuffer[TA],
    mut right: DeviceBuffer[TB],
    mut left_scale: DeviceBuffer[TS],
    mut right_scale: DeviceBuffer[TS],
    m: Int,
    n: Int,
    k: Int,
    a_si: Int,
    a_sp: Int,
    b_sp: Int,
    b_sj: Int,
) raises:
    """THE product's launch, enqueued (the caller waits): C[i, j] = sum over p of A[i * a_si + p * a_sp] *
    B[p * b_sp + j * b_sj], m x n cells of k steps each, into the float32 words of `product`. An operand of kind FP8_F32 is
    the uint32 words of float32 numbers (TA or TB uint32), any other kind codes of its storage type whose scale byte is
    word 0 of its scale buffer; two bfloat16 operands, which have no scale, are linalg.matmul_bf16's kernel
    (gemm/bf16_kernel.mojo). Five distinct buffers: a launch takes no buffer twice. TS uint8: the scale bytes of block-scaled
    rows (`operand_gemm_kernel`), for rows by rows alone: k the elements of a row, `a_si` and `b_sj` k, the steps 1."""
    comptime if KA == OPERAND_BF16 or KB == OPERAND_BF16:
        comptime assert KA == KB, "a bfloat16 operand is multiplied by a bfloat16 operand here"
        bf16_gemm_enqueue(ctx, product, left, right, m, n, k, a_si, a_sp, b_sp, b_sj)
    else:
        var partition = contract_partition(k)
        var cells = m * n
        var per = launch_slice_cells(cells, k, SLICE_STEPS_DECODED, FP8_TPB)
        var cell0 = 0
        while cell0 < cells:  # driver-loop: over launches (one but for a very large product on Apple)
            var cell1 = min(cell0 + per, cells)
            ctx.enqueue_function[operand_gemm_kernel[KA, KB, TA, TB, TS]](
                product.unsafe_ptr(), left.unsafe_ptr(), right.unsafe_ptr(), left_scale.unsafe_ptr(),
                right_scale.unsafe_ptr(), Int32(n), Int32(k), Int32(partition[0]), Int32(partition[1]), Int32(a_si),
                Int32(a_sp), Int32(b_sp), Int32(b_sj), Int32(cell0), Int32(cell1),
                grid_dim=(_blocks(cell1 - cell0), 1, 1),
                block_dim=(FP8_TPB, 1, 1),
            )
            cell0 = cell1
            if cell0 < cells:
                ctx.synchronize()


@always_inline
def operand_first_count(count: Int) -> Int:
    """The words of the first level of a pack of `count` elements (`operand_pack_enqueue`'s `first`)."""
    return (count + FP8_RUN - 1) // FP8_RUN


@always_inline
def operand_second_count(count: Int) -> Int:
    """The words of its second level (`second`); the third level and the scale are one word each."""
    return (operand_first_count(count) + FP8_RUN - 1) // FP8_RUN


def operand_int_gemm_enqueue[KIND: Int, T: DType, ROWS: Bool = False](
    ctx: DeviceContext,
    mut product: DeviceBuffer[DType.uint32],
    mut left: DeviceBuffer[T],
    mut right: DeviceBuffer[T],
    mut left_exponent: DeviceBuffer[DType.uint32],
    mut right_exponent: DeviceBuffer[DType.uint32],
    m: Int,
    n: Int,
    k: Int,
    a_si: Int,
    a_sp: Int,
    b_sp: Int,
    b_sj: Int,
) raises:
    """THE product of two integer operands of one kind, enqueued (the caller waits): `operand_gemm_enqueue`'s
    request with integer codes (OPERAND_I8: T int8; OPERAND_I15: T int16; OPERAND_I4: T uint8, two a byte) and the
    exponent words a pack left, one a tensor, or with ROWS one a row of each side (`operand_int_gemm_kernel`). The
    caller holds k within the kind's bound (gemm/operand_cells.mojo `operand_max_k`). Five distinct buffers."""
    var cells = m * n
    var per = launch_slice_cells(cells, k, SLICE_STEPS_INTEGER, FP8_TPB)
    var cell0 = 0
    while cell0 < cells:  # driver-loop: over launches (one but for a very large product on Apple)
        var cell1 = min(cell0 + per, cells)
        ctx.enqueue_function[operand_int_gemm_kernel[KIND, T, ROWS]](
            product.unsafe_ptr(), left.unsafe_ptr(), right.unsafe_ptr(), left_exponent.unsafe_ptr(),
            right_exponent.unsafe_ptr(), Int32(n), Int32(k), Int32(a_si), Int32(a_sp), Int32(b_sp), Int32(b_sj),
            Int32(cell0), Int32(cell1),
            grid_dim=(_blocks(cell1 - cell0), 1, 1),
            block_dim=(FP8_TPB, 1, 1),
        )
        cell0 = cell1
        if cell0 < cells:
            ctx.synchronize()


def operand_pack_enqueue[ELEMENT: Int, T: DType, ROWS: Bool = False](
    ctx: DeviceContext,
    mut codes: DeviceBuffer[T],
    mut x: DeviceBuffer[DType.uint32],
    mut scale: DeviceBuffer[DType.uint32],
    mut first: DeviceBuffer[DType.uint32],
    mut second: DeviceBuffer[DType.uint32],
    mut top: DeviceBuffer[DType.uint32],
    count: Int,
    saturate: Bool,
    cols: Int = 0,
) raises:
    """THE pack's five launches, enqueued (the caller waits, and keeps every buffer until then): the `count` float32
    words of `x` into `codes`, the tensor's scale byte into word 0 of `scale`. `first`, `second` and `top` are the
    levels' own words (`operand_first_count`, `operand_second_count`, 1); they are written before they are read.
    ELEMENT is any packed kind of gemm/operand_cells.mojo and T its codes' storage type (lane w970); a kind without a
    scale (OPERAND_BF16) is one launch, the pack alone, and reads none of the four scale buffers. ROWS: the codes of each
    row of `cols` elements begin on a storage element (linalg.to_fp4), at the one scale."""
    comptime if operand_has_scale(ELEMENT):
        comptime SCAN = operand_scan(ELEMENT)
        var first_count = operand_first_count(count)
        var second_count = operand_second_count(count)
        ctx.enqueue_function[operand_largest_kernel[SCAN]](
            first.unsafe_ptr(), x.unsafe_ptr(), Int32(count),
            grid_dim=(_blocks(first_count), 1, 1), block_dim=(FP8_TPB, 1, 1),
        )
        ctx.enqueue_function[operand_largest_kernel[SCAN]](
            second.unsafe_ptr(), first.unsafe_ptr(), Int32(first_count),
            grid_dim=(_blocks(second_count), 1, 1), block_dim=(FP8_TPB, 1, 1),
        )
        # (second_count is at most FP8_RUN: one run, one word)
        ctx.enqueue_function[operand_largest_kernel[SCAN]](
            top.unsafe_ptr(), second.unsafe_ptr(), Int32(second_count), grid_dim=(1, 1, 1), block_dim=(FP8_TPB, 1, 1),
        )
        ctx.enqueue_function[operand_scale_kernel[ELEMENT]](
            scale.unsafe_ptr(), top.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(FP8_TPB, 1, 1),
        )
    comptime if ROWS:
        comptime assert operand_has_scale(ELEMENT), "the rows' pack reads the scale word"
        var rows = count // cols
        var parts = rows * ((cols + FP8_PACK_RUN - 1) // FP8_PACK_RUN)
        ctx.enqueue_function[operand_rows_pack_kernel[ELEMENT, T, True]](
            codes.unsafe_ptr(), x.unsafe_ptr(), scale.unsafe_ptr(), Int32(rows), Int32(cols),
            UInt32(operand_limit(ELEMENT, saturate)),
            grid_dim=(_blocks(parts), 1, 1), block_dim=(FP8_TPB, 1, 1),
        )
    else:
        var runs = (count + FP8_PACK_RUN - 1) // FP8_PACK_RUN
        ctx.enqueue_function[operand_pack_kernel[ELEMENT, T]](
            codes.unsafe_ptr(), x.unsafe_ptr(), scale.unsafe_ptr(), Int32(count), UInt32(operand_limit(ELEMENT, saturate)),
            grid_dim=(_blocks(runs), 1, 1), block_dim=(FP8_TPB, 1, 1),
        )


def _scale_word(ctx: DeviceContext, word: List[UInt32], at: Int) raises -> DeviceBuffer[DType.uint32]:
    """One scale byte the host holds, as a device word: its upload is enqueued (the caller names `word` after its wait)."""
    var made = ctx.enqueue_create_buffer[DType.uint32](1)
    ctx.enqueue_copy(dst_buf=made, src_ptr=_U32(unsafe_from_address=Int(word.unsafe_ptr()) + 4 * at))
    return made^


def _gemm_run[KA: Int, KB: Int, TA: DType, TB: DType](a: List[Int], p: List[Int], there: Int) raises:
    """The product with both operands' kinds known at compile time: the operands where they lie or uploaded once, the
    two scale words, the launch, the product where it stays or downloaded once, one wait."""
    var m = p[0]
    var n = p[1]
    var k = p[2]
    var cells = m * n
    var strides = operand_strides(p[3], m, n, k)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var left = lent_words[TA](ctx, a[1], m * k, there & 2 != 0)
    var right = lent_words[TB](ctx, a[2], n * k, there & 4 != 0)
    var product = answer_words[DType.uint32](ctx, a[0], cells, there & 1 != 0)
    var scales: List[UInt32] = [UInt32(p[6]), UInt32(p[7])]
    var left_scale = _scale_word(ctx, scales, 0)
    var right_scale = _scale_word(ctx, scales, 1)
    operand_gemm_enqueue[KA, KB, TA, TB](
        ctx, product, left, right, left_scale, right_scale, m, n, k, strides[0], strides[1], strides[2], strides[3]
    )
    answer_land[DType.uint32](ctx, product, a[0], cells, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = len(scales)  # read by the two uploads above
    _ = left^
    _ = right^
    _ = product^
    _ = left_scale^
    _ = right_scale^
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


def _rounded_run[KIND: Int, T: DType](a: List[Int], p: List[Int], there: Int) raises:
    """A product of two float32 arrays rounded to the format KIND (codes of storage type T; lane w970): each packed
    whole on the device, then multiplied there, no word brought to the host between: the launches a layer of a
    multi-layer perceptron with that operand format enqueues. The levels' words serve both packs (the queue runs them in
    order); one wait."""
    var m = p[0]
    var n = p[1]
    var k = p[2]
    var cells = m * n
    var strides = operand_strides(p[3], m, n, k)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var x_left = lent_words[DType.uint32](ctx, a[1], m * k, there & 2 != 0)
    var x_right = lent_words[DType.uint32](ctx, a[2], n * k, there & 4 != 0)
    var product = answer_words[DType.uint32](ctx, a[0], cells, there & 1 != 0)
    var left = ctx.enqueue_create_buffer[T](operand_code_count(KIND, m * k))
    var right = ctx.enqueue_create_buffer[T](operand_code_count(KIND, n * k))
    var largest = max(m * k, n * k)
    var first = ctx.enqueue_create_buffer[DType.uint32](operand_first_count(largest))
    var second = ctx.enqueue_create_buffer[DType.uint32](operand_second_count(largest))
    var top = ctx.enqueue_create_buffer[DType.uint32](1)
    var left_scale = ctx.enqueue_create_buffer[DType.uint32](1)
    var right_scale = ctx.enqueue_create_buffer[DType.uint32](1)
    operand_pack_enqueue[KIND, T](ctx, left, x_left, left_scale, first, second, top, m * k, True)
    operand_pack_enqueue[KIND, T](ctx, right, x_right, right_scale, first, second, top, n * k, True)
    comptime if operand_is_integer(KIND):
        operand_int_gemm_enqueue[KIND, T](
            ctx, product, left, right, left_scale, right_scale, m, n, k, strides[0], strides[1], strides[2], strides[3]
        )
    else:
        operand_gemm_enqueue[KIND, KIND, T, T](
            ctx, product, left, right, left_scale, right_scale, m, n, k, strides[0], strides[1], strides[2], strides[3]
        )
    answer_land[DType.uint32](ctx, product, a[0], cells, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = x_left^
    _ = x_right^
    _ = product^
    _ = left^
    _ = right^
    _ = first^
    _ = second^
    _ = top^
    _ = left_scale^
    _ = right_scale^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()


def operand_product_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """The product of two float32 arrays rounded to one operand format (lane w970): addresses (c, a, b), params (m, n,
    k, op, kind); returns the cells. `there`: module note. The kind is chosen once a call."""
    operand_product_check("an operand-format product", a, p)
    if p[4] == MX_E2M1:
        _rounded_run[MX_E2M1, DType.uint8](a, p, there)
    elif p[4] == MX_F16:
        _rounded_run[MX_F16, DType.uint16](a, p, there)
    elif p[4] == OPERAND_BF16:
        _rounded_run[OPERAND_BF16, DType.uint16](a, p, there)
    elif p[4] == OPERAND_I8:
        _rounded_run[OPERAND_I8, DType.int8](a, p, there)
    elif p[4] == OPERAND_I4:
        _rounded_run[OPERAND_I4, DType.uint8](a, p, there)
    else:
        _rounded_run[OPERAND_I15, DType.int16](a, p, there)
    return p[0] * p[1]


# ---- rows of 4-bit integers, one exponent a row (linalg.quantize_int4, dequantize_int4, matmul_int4)


@always_inline
def operand_rows_runs(rows: Int, cols: Int) -> Int:
    """The words of the largest magnitudes of a rows' pack (`operand_rows_pack_enqueue`'s `tops`)."""
    return rows * ((cols + FP8_RUN - 1) // FP8_RUN)


def operand_rows_pack_enqueue[KIND: Int, T: DType](
    ctx: DeviceContext,
    mut codes: DeviceBuffer[T],
    mut x: DeviceBuffer[DType.uint32],
    mut scales: DeviceBuffer[DType.uint32],
    mut tops: DeviceBuffer[DType.uint32],
    rows: Int,
    cols: Int,
) raises:
    """Rows of float32 words into integer codes with one exponent word a row: three launches, enqueued (the caller waits,
    and keeps every buffer until then). `tops`: `operand_rows_runs` words of the pack's own, written before they are read."""
    comptime SCAN = operand_scan(KIND)
    var runs = operand_rows_runs(rows, cols)
    ctx.enqueue_function[operand_rows_largest_kernel[SCAN]](
        tops.unsafe_ptr(), x.unsafe_ptr(), Int32(rows), Int32(cols),
        grid_dim=(_blocks(runs), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    ctx.enqueue_function[operand_rows_scale_kernel[KIND]](
        scales.unsafe_ptr(), tops.unsafe_ptr(), Int32(rows), Int32(runs // rows),
        grid_dim=(_blocks(rows), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    var parts = rows * ((cols + FP8_PACK_RUN - 1) // FP8_PACK_RUN)
    ctx.enqueue_function[operand_rows_pack_kernel[KIND, T]](
        codes.unsafe_ptr(), x.unsafe_ptr(), scales.unsafe_ptr(), Int32(rows), Int32(cols),
        UInt32(operand_limit(KIND, True)),
        grid_dim=(_blocks(parts), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )


def int4_rows_pack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To pack rows: addresses (codes, exponents, x), params (rows, cols); returns the element count. `there`: module
    note."""
    operand_rows_check("quantize_int4", a, p, False)
    var rows = p[0]
    var cols = p[1]
    var count = rows * operand_code_count(OPERAND_I4, cols)
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var x = lent_words[DType.uint32](ctx, a[2], rows * cols, there & 4 != 0)
    var codes = answer_words[DType.uint8](ctx, a[0], count, there & 1 != 0)
    var exponents = answer_words[DType.uint32](ctx, a[1], rows, there & 2 != 0)
    var tops = ctx.enqueue_create_buffer[DType.uint32](operand_rows_runs(rows, cols))
    operand_rows_pack_enqueue[OPERAND_I4, DType.uint8](ctx, codes, x, exponents, tops, rows, cols)
    answer_land[DType.uint8](ctx, codes, a[0], count, there & 1 != 0, MEMBER_U8)
    answer_land[DType.uint32](ctx, exponents, a[1], rows, there & 2 != 0, MEMBER_I32)
    ctx.synchronize()
    _ = x^
    _ = codes^
    _ = exponents^
    _ = tops^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return rows * cols


def int4_rows_unpack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To unpack rows: addresses (values, codes, exponents), params (rows, cols); returns the element count. `there`:
    module note."""
    operand_rows_check("dequantize_int4", a, p, False)
    var rows = p[0]
    var cols = p[1]
    var count = rows * cols
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var codes = lent_words[DType.uint8](ctx, a[1], rows * operand_code_count(OPERAND_I4, cols), there & 2 != 0)
    var exponents = lent_words[DType.uint32](ctx, a[2], rows, there & 4 != 0)
    var values = answer_words[DType.uint32](ctx, a[0], count, there & 1 != 0)
    ctx.enqueue_function[int4_rows_unpack_kernel](
        values.unsafe_ptr(), codes.unsafe_ptr(), exponents.unsafe_ptr(), Int32(count), Int32(cols),
        grid_dim=(_blocks(count), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    answer_land[DType.uint32](ctx, values, a[0], count, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = codes^
    _ = exponents^
    _ = values^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return count


struct _PackedRows[TS: DType](Movable):
    """One operand of a product of rows of codes on the device: its codes and its scale words (TS uint32: the exponents of
    4-bit integers, one a row; uint8: the scale bytes of block-scaled rows), given; or, from float32 numbers, room for them,
    into which the caller enqueues the pack. The numbers' words (`x`) and the pack's own (`tops`) live until the run's wait."""
    var codes: DeviceBuffer[DType.uint8]
    var scales: DeviceBuffer[Self.TS]
    var x: DeviceBuffer[DType.uint32]
    var tops: DeviceBuffer[DType.uint32]

    def __init__(out self, ctx: DeviceContext, at: Int, scales_at: Int, rows: Int, bytes: Int, scales: Int, numbers: Int,
                 lent: Bool, scales_lent: Bool) raises:
        """`scales`: the scale words of the operand; `numbers`: the float32 numbers of a row, 0 for codes."""
        if numbers == 0:
            self.codes = lent_words[DType.uint8](ctx, at, rows * bytes, lent)
            self.scales = lent_words[Self.TS](ctx, scales_at, scales, scales_lent)
            self.x = ctx.enqueue_create_buffer[DType.uint32](1)
            self.tops = ctx.enqueue_create_buffer[DType.uint32](1)
        else:
            self.codes = ctx.enqueue_create_buffer[DType.uint8](rows * bytes)
            self.scales = ctx.enqueue_create_buffer[Self.TS](scales)
            self.x = lent_words[DType.uint32](ctx, at, rows * numbers, lent)
            # (a block's pack holds its largest magnitude in a register)
            self.tops = ctx.enqueue_create_buffer[DType.uint32](
                operand_rows_runs(rows, numbers) if Self.TS == DType.uint32 else 1
            )


def int4_rows_gemm_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """The product of rows of 4-bit codes by rows, C[m x n] = Q_a . Q_b^T (gemm/operand_cells.mojo `operand_rows_check` has
    the request); returns the cells. A float32 operand is packed on the queue before the product: no word comes to the host
    between, one wait. `there`: module note."""
    operand_rows_check("matmul_int4", a, p, True)
    var m = p[0]
    var n = p[1]
    var bytes = p[2]
    var cells = m * n
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var left = _PackedRows[DType.uint32](ctx, a[1], a[2], m, bytes, m, p[3], there & 2 != 0, there & 4 != 0)
    var right = _PackedRows[DType.uint32](ctx, a[3], a[4], n, bytes, n, p[4], there & 8 != 0, there & 16 != 0)
    if p[3] != 0:
        operand_rows_pack_enqueue[OPERAND_I4, DType.uint8](ctx, left.codes, left.x, left.scales, left.tops, m, p[3])
    if p[4] != 0:
        operand_rows_pack_enqueue[OPERAND_I4, DType.uint8](ctx, right.codes, right.x, right.scales, right.tops, n, p[4])
    var product = answer_words[DType.uint32](ctx, a[0], cells, there & 1 != 0)
    operand_int_gemm_enqueue[OPERAND_I4, DType.uint8, True](
        ctx, product, left.codes, right.codes, left.scales, right.scales, m, n, bytes, bytes, 1, 1, bytes
    )
    answer_land[DType.uint32](ctx, product, a[0], cells, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = left^
    _ = right^
    _ = product^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()
    return cells


# ---- rows of block-scaled elements (linalg.matmul_mxfp8, matmul_mxfp4)


def _mx_rows_run[KA: Int, KB: Int](a: List[Int], p: List[Int], there: Int) raises:
    """The product of block-scaled rows with both elements known at compile time: each float32 operand packed by the block
    conversions' own launch (gemm/mx_device.mojo), then THE product's launch with the blocks' scales; no word comes to the
    host between, one wait."""
    var m = p[0]
    var n = p[1]
    var bytes = p[2]
    var k = operand_row_elements(KA, bytes)
    var across = mx_blocks(k)
    var cells = m * n
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var left = _PackedRows[DType.uint8](ctx, a[1], a[2], m, bytes, m * across, p[3], there & 2 != 0, there & 4 != 0)
    var right = _PackedRows[DType.uint8](ctx, a[3], a[4], n, bytes, n * across, p[4], there & 8 != 0, there & 16 != 0)
    if p[3] != 0:
        mx_pack_enqueue[KA](ctx, left.codes, left.scales, left.x, m, p[3], True)
    if p[4] != 0:
        mx_pack_enqueue[KB](ctx, right.codes, right.scales, right.x, n, p[4], True)
    var product = answer_words[DType.uint32](ctx, a[0], cells, there & 1 != 0)
    operand_gemm_enqueue[KA, KB, DType.uint8, DType.uint8, DType.uint8](
        ctx, product, left.codes, right.codes, left.scales, right.scales, m, n, k, k, 1, 1, k
    )
    answer_land[DType.uint32](ctx, product, a[0], cells, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = left^
    _ = right^
    _ = product^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()


def mx_rows_gemm_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """The product of block-scaled rows by rows, C[m x n] = A . B^T (gemm/operand_cells.mojo `operand_rows_check` with
    `blocks` has the request, ROWS OF BLOCKS the definition); returns the cells. The elements are chosen once a call.
    `there`: module note."""
    operand_rows_check("a block-scaled product", a, p, True, True)
    if p[5] == MX_E2M1:
        _mx_rows_run[MX_E2M1, MX_E2M1](a, p, there)
    elif p[5] == MX_E4M3:
        if p[6] == MX_E4M3:
            _mx_rows_run[MX_E4M3, MX_E4M3](a, p, there)
        else:
            _mx_rows_run[MX_E4M3, MX_E5M2](a, p, there)
    elif p[6] == MX_E4M3:
        _mx_rows_run[MX_E5M2, MX_E4M3](a, p, there)
    else:
        _mx_rows_run[MX_E5M2, MX_E5M2](a, p, there)
    return p[0] * p[1]


# ---- an array with one scale (linalg.to_fp8, to_fp16, to_fp4 and the way back)


def _pack_run[ELEMENT: Int, T: DType, ROWS: Bool](a: List[Int], count: Int, cols: Int, saturate: Bool, there: Int) raises:
    """ROWS (4-bit codes): each row of `cols` elements begins on a byte."""
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    comptime HELD = MEMBER_F16 if T == DType.uint16 else MEMBER_U8
    var held = count // cols * operand_code_count(ELEMENT, cols)
    var x = lent_words[DType.uint32](ctx, a[2], count, there & 4 != 0)
    var codes = answer_words[T](ctx, a[0], held, there & 1 != 0)
    var first = ctx.enqueue_create_buffer[DType.uint32](operand_first_count(count))
    var second = ctx.enqueue_create_buffer[DType.uint32](operand_second_count(count))
    var top = ctx.enqueue_create_buffer[DType.uint32](1)
    var scale = ctx.enqueue_create_buffer[DType.uint32](1)
    operand_pack_enqueue[ELEMENT, T, ROWS](ctx, codes, x, scale, first, second, top, count, saturate, cols)
    answer_land[T](ctx, codes, a[0], held, there & 1 != 0, HELD)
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


def operand_pack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To pack an array with one scale: addresses (codes, scale, x), params (count, element, saturate, and the elements of a
    row: gemm/operand_cells.mojo `operand_convert_check`); the scale is one uint32 word of the host, never device memory.
    Returns the element count. `there`: module note."""
    var cols = operand_convert_check("an array's pack", a, p, True)
    if there & 2 != 0:
        raise Error("RuntimeError: mojolearn core: the scale of an array's pack is an integer of the host")
    if p[1] == MX_E4M3:
        _pack_run[MX_E4M3, DType.uint8, False](a, p[0], cols, p[2] != 0, there)
    elif p[1] == MX_E5M2:
        _pack_run[MX_E5M2, DType.uint8, False](a, p[0], cols, p[2] != 0, there)
    elif p[1] == MX_F16:
        _pack_run[MX_F16, DType.uint16, False](a, p[0], cols, p[2] != 0, there)
    else:
        _pack_run[MX_E2M1, DType.uint8, True](a, p[0], cols, True, there)
    return p[0]


def _unpack_run[ELEMENT: Int, T: DType](a: List[Int], count: Int, cols: Int, scale: Int, there: Int) raises:
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var codes = lent_words[T](ctx, a[1], count // cols * operand_code_count(ELEMENT, cols), there & 2 != 0)
    var values = answer_words[DType.uint32](ctx, a[0], count, there & 1 != 0)
    ctx.enqueue_function[operand_unpack_kernel[ELEMENT, T]](
        values.unsafe_ptr(), codes.unsafe_ptr(), Int32(count), Int32(cols), UInt32(scale),
        grid_dim=(_blocks(count), 1, 1), block_dim=(FP8_TPB, 1, 1),
    )
    answer_land[DType.uint32](ctx, values, a[0], count, there & 1 != 0, MEMBER_F32)
    ctx.synchronize()
    _ = codes^
    _ = values^
    # DEVIATION 3010: drain the frees the buffers above enqueued.
    ctx.synchronize()


def operand_unpack_native(a: List[Int], p: List[Int], there: Int = 0) raises -> Int:
    """To unpack an array with one scale: addresses (values, codes), params (count, element, scale, and the elements of a
    row); returns the element count. `there`: module note."""
    var cols = operand_convert_check("an array's unpack", a, p, False)
    if p[1] == MX_E4M3:
        _unpack_run[MX_E4M3, DType.uint8](a, p[0], cols, p[2], there)
    elif p[1] == MX_E5M2:
        _unpack_run[MX_E5M2, DType.uint8](a, p[0], cols, p[2], there)
    elif p[1] == MX_F16:
        _unpack_run[MX_F16, DType.uint16](a, p[0], cols, p[2], there)
    else:
        _unpack_run[MX_E2M1, DType.uint8](a, p[0], cols, p[2], there)
    return p[0]
