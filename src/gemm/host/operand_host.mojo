# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""REDUCED OPERANDS OF A MATRIX PRODUCT on the host column (lane w950, 2026-12-26, FP8; lane w970, 2026-12-27, every
format): the products and the two conversions of
the table mojolearn.fp8.functions.v1 (gemm/operand_fn_entry.mojo), the host twin of gemm/operand_device.mojo. Every cell is
gemm/operand_cells.mojo's one body, and that file has the definition.

THE SPLITS. A cell of the product is a function of one row of op(A) and one column of op(B): the rows of C are the units.
An element of a conversion is a function of its own word and the tensor's scale: the elements are the units, and the
tensor's largest magnitude is a maximum over runs, exact in any order. Each split asks the one minimum-work rule
(core/host_predict_threads.mojo). A thread count moves no bit.

THE OTHER OPERAND FORMATS (lane w970, 2026-12-27; gemm/operand_cells.mojo has the table): the same pack with the kind's
codes, scan and scale (`operand_pack_host_run`), the same product for the floating kinds (`operand_gemm_host_strides`, whose
cell reads every floating kind) and the exact integer product (`operand_int_gemm_host_strides`).
`operand_product_native` packs two float32 arrays by one format's rule and multiplies them: the two functions a layer
of a multi-layer perceptron with that operand format runs (sequence/operand_mlp_step.mojo).

ROWS OF 4-BIT INTEGERS (linalg.quantize_int4, dequantize_int4, matmul_int4): the same pack a row at a time
(`int4_rows_pack_native`), its reading (`int4_rows_unpack_native`) and the integer product with an exponent a row
(`operand_int_gemm_host_words` with ROWS, the body of `operand_int_gemm_host_strides`).

ROWS OF BLOCKS (linalg.matmul_mxfp8, matmul_mxfp4): the same product with the scale bytes of the two tensors' blocks
(`operand_gemm_host_words` with TS uint8, the body of `operand_gemm_host_strides`); a float32 operand is packed before it by
gemm/host/mx_host.mojo's one run.

NAMES (lane w972, 2026-12-27): `operand_gemm_host_strides` and `operand_pack_host_run` serve every kind (they were
`fp8_gemm_host_strides` and `fp8_pack_host_run`), and so do `operand_pack_native`, `operand_unpack_native` and
`operand_unpack_host_run` (linalg.to_fp8, to_fp16, to_fp4 and the way back); a name that begins with `fp8_` is FP8's own
product.

A LEAF: it imports the body, the address readers and the split, and no linear algebra beside them. State: none."""
from std.memory import bitcast

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.hostptr import u32_ptr
from gemm.checks.gemm_fold import contract_partition
from core.operand_kinds import operand_kind_bits
from gemm.host.mx_host import mx_pack_host_run
from gemm.operand_cells import (
    FP8_F32, OPERAND_BF16, OPERAND_I15, OPERAND_I4, OPERAND_I8, fp8_gemm_check, operand_block_cell, operand_bytes,
    operand_code_count, operand_convert_check, operand_fold_cell, operand_has_scale, operand_int4_value, operand_int_cell,
    operand_is_integer, operand_largest, operand_limit, operand_pack_run, operand_product_check, operand_row_elements,
    operand_rows_check, operand_scale, operand_scan, operand_strides,
)
from gemm.mx_cells import MX_BLOCK, MX_E2M1, MX_E4M3, MX_E5M2, MX_F16, mx_blocks, mx_unpack_value

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: The scalar operations of one step of a cell (two decodes, the multiply-add, its flush), of one packed element
#: (`mx_pack_value`, and its share of the scan) and of one unpacked element, for the split's rule: counted in the bodies.
comptime _STEP_WORK = 40
comptime _PACK_WORK = 28
comptime _UNPACK_WORK = 18
#: one step of an integer cell (two loads, the product, the add): counted in `operand_int_cell`
comptime _INT_STEP_WORK = 6


def _bytes(address: Int) raises -> _U8P:
    return _operand[DType.uint8](address)


# an operand's words in their own storage type: uint8 codes, or the uint32 words of float32 numbers
from gemm.host.address_words import gemm_words_at as _operand


def fp8_gemm_host_run[KA: Int, KB: Int, TA: DType, TB: DType](
    c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, op: Int, a_scale: Int, b_scale: Int
) raises:
    """C[m x n] = op(A) . op(B) into the float32 words at `c_at`; an operand of kind FP8_F32 is float32 words (its T
    uint32), any other kind its code bytes (T uint8) with the scale byte given."""
    var strides = operand_strides(op, m, n, k)
    operand_gemm_host_strides[KA, KB, TA, TB](
        c_at, a_at, b_at, m, n, k, strides[0], strides[1], strides[2], strides[3], a_scale, b_scale
    )


def operand_gemm_host_strides[KA: Int, KB: Int, TA: DType, TB: DType](
    c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int, a_scale: Int,
    b_scale: Int,
) raises:
    """THE product on the host: C[i, j] = sum over p of A[i * a_si + p * a_sp] * B[p * b_sp + j * b_sj], the four strides of
    the float32 contract's section 3 themselves (gemm/operand_device.mojo `operand_gemm_enqueue`'s twin: a caller that reads an
    operand through a view passes its strides and copies nothing)."""
    var words: List[UInt32] = [UInt32(a_scale), UInt32(b_scale)]
    var words_at = Int(words.unsafe_ptr())
    operand_gemm_host_words[KA, KB, TA, TB, DType.uint32](
        c_at, a_at, b_at, m, n, k, a_si, a_sp, b_sp, b_sj, words_at, words_at + 4
    )
    _ = len(words)  # read through its address above


def operand_gemm_host_words[KA: Int, KB: Int, TA: DType, TB: DType, TS: DType](
    c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int,
    a_scales_at: Int, b_scales_at: Int,
) raises:
    """`operand_gemm_host_strides` with the scales where they lie (gemm/operand_device.mojo `operand_gemm_kernel`'s twin): TS
    uint32, one scale word each; TS uint8, the scale bytes of block-scaled rows, for rows by rows alone (`a_si` and `b_sj`
    k, the steps 1: gemm/operand_cells.mojo ROWS OF BLOCKS)."""
    comptime assert TS == DType.uint32 or TS == DType.uint8, "one scale word a tensor, or the scale bytes of its blocks"
    var c = u32_ptr(c_at)
    var a = _operand[TA](a_at)
    var b = _operand[TB](b_at)
    var scales_a = _operand[TS](a_scales_at)
    var scales_b = _operand[TS](b_scales_at)
    var across = mx_blocks(k)
    var partition = contract_partition(k)
    var leaf = partition[0]
    var leaves = partition[1]
    var sa = scales_a.unsafe_load(0).cast[DType.uint32]()
    var sb = scales_b.unsafe_load(0).cast[DType.uint32]()
    # the whole call's steps for the split's rule, held below 2^62 (m * n and k are each at most 2^30)
    var tasks = host_predict_task_count_work(m, min(m * n, 1 << 26) * min(k, 1 << 26) * _STEP_WORK)
    var chunk = host_predict_chunk(m, tasks)

    def _part(task: Int) {
        imm c, imm a, imm b, imm m, imm n, imm k, imm leaf, imm leaves, imm a_si, imm a_sp, imm b_sp, imm b_sj, imm sa,
        imm sb, imm chunk, imm scales_a, imm scales_b, imm across
    }:
        for i in range(task * chunk, min((task + 1) * chunk, m)):  # parallel: this task's rows of C
            var into = c.unsafe_offset(i * n)
            var a_row = i * a_si
            for j in range(n):
                var value: Float32
                comptime if TS == DType.uint8:
                    value = operand_block_cell[KA, KB](
                        a, b, scales_a.unsafe_offset(i * across), scales_b.unsafe_offset(j * across), a_row, j * b_sj, k,
                        leaf, leaves,
                    )
                else:
                    value = operand_fold_cell[KA, KB](a, b, sa, sb, a_row, a_sp, j * b_sj, b_sp, k, leaf, leaves)
                into.unsafe_store(j, bitcast[DType.uint32](value))

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def operand_pack_host_run[ELEMENT: Int, T: DType, ROWS: Bool = False](
    codes_at: Int, scale_at: Int, x_at: Int, count: Int, saturate: Bool, cols: Int = 0
) raises:
    """The `count` float32 words at `x_at` into their codes, and the tensor's one scale word into the uint32 word at
    `scale_at`. ELEMENT is any packed kind of gemm/operand_cells.mojo (the 8-bit elements; lane w970: MX_E2M1, MX_F16,
    OPERAND_BF16, OPERAND_I8, OPERAND_I15, OPERAND_I4) and T its codes' storage type (uint8; uint16; int8; int16). A kind without
    a scale (OPERAND_BF16) is not scanned and writes no scale word. ROWS: the codes of each row of `cols` elements begin on a
    storage element (linalg.to_fp4), at the one scale; the runs of MX_BLOCK elements of the rows are then the pack's units."""
    var limit = UInt32(operand_limit(ELEMENT, saturate))
    var codes = _operand[T](codes_at)
    var x = u32_ptr(x_at)
    var tasks = max(host_predict_task_count_work(count, count * _PACK_WORK), 1)
    var chunk = host_predict_chunk(count, tasks)
    comptime if ELEMENT == MX_E2M1 or ELEMENT == OPERAND_I4:
        chunk += chunk & 1  # two codes a byte: a task owns whole bytes (a later task may then have no element)
    var scale = UInt32(0)
    comptime if operand_has_scale(ELEMENT):
        # the largest magnitude of each task's run, then of the runs: a maximum, the same word however the runs are cut
        var runs = List[UInt32](length=tasks, fill=UInt32(0))
        var runs_at = u32_ptr(Int(runs.unsafe_ptr()))

        def _scan(task: Int) {imm runs_at, imm x, imm count, imm chunk}:
            comptime SCAN = operand_scan(ELEMENT)
            var first = task * chunk
            runs_at.unsafe_store(task, operand_largest[SCAN](x, first, max(min(chunk, count - first), 0)))

        if tasks <= 1:
            _scan(0)
        else:
            host_parallelize(_scan, tasks)
        comptime FOLD = operand_scan(ELEMENT)
        var largest = operand_largest[FOLD](runs_at, 0, tasks)
        _ = len(runs)  # written and read through `runs_at` above
        scale = operand_scale[ELEMENT](largest)
        u32_ptr(scale_at).unsafe_store(0, scale)

    comptime if ROWS:
        var held = operand_code_count(ELEMENT, cols)
        var across = mx_blocks(cols)
        var units = count // cols * across
        var row_tasks = host_predict_task_count_work(units, count * _PACK_WORK)
        var row_chunk = host_predict_chunk(units, row_tasks)

        def _rows(task: Int) {
            imm codes, imm x, imm cols, imm held, imm across, imm units, imm row_chunk, imm scale, imm limit
        }:
            for u in range(task * row_chunk, min((task + 1) * row_chunk, units)):  # parallel: this task's runs
                var row = u // across
                var first = (u - row * across) * MX_BLOCK
                operand_pack_run[ELEMENT](
                    codes.unsafe_offset(row * held), x.unsafe_offset(row * cols), first, min(first + MX_BLOCK, cols), scale,
                    limit,
                )

        if row_tasks <= 1:
            _rows(0)
        else:
            host_parallelize(_rows, row_tasks)
        return

    def _part(task: Int) {imm codes, imm x, imm count, imm chunk, imm scale, imm limit}:
        # parallel: this task's elements
        operand_pack_run[ELEMENT](codes, x, task * chunk, min((task + 1) * chunk, count), scale, limit)

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def operand_int_gemm_host_strides[KIND: Int, T: DType](
    c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int,
    a_exponent: Int, b_exponent: Int,
) raises:
    """THE product of two integer operands of one kind on the host (gemm/operand_cells.mojo `operand_int_cell`; lane w970):
    C[i, j] = (the exact sum over p of A[i * a_si + p * a_sp] * B[p * b_sp + j * b_sj]) rescaled, into the float32 words
    at `c_at`. `a_exponent`, `b_exponent`: the operands' scale words as a pack left them (an Int32's bits). The rows of
    C are the units, as in `operand_gemm_host_strides`; the caller holds k within the kind's bound."""
    var words: List[UInt32] = [UInt32(a_exponent), UInt32(b_exponent)]
    var words_at = Int(words.unsafe_ptr())
    operand_int_gemm_host_words[KIND, T, False](
        c_at, a_at, b_at, m, n, k, a_si, a_sp, b_sp, b_sj, words_at, words_at + 4
    )
    _ = len(words)  # read through its address above


def operand_int_gemm_host_words[KIND: Int, T: DType, ROWS: Bool](
    c_at: Int, a_at: Int, b_at: Int, m: Int, n: Int, k: Int, a_si: Int, a_sp: Int, b_sp: Int, b_sj: Int,
    a_exponents_at: Int, b_exponents_at: Int,
) raises:
    """`operand_int_gemm_host_strides` with the exponents where they lie: with ROWS one a row of a and one a row of b (C =
    a . b^T of rows of codes; the strides and k then count storage elements, gemm/operand_cells.mojo ROWS OF INTEGER
    CODES), else one word each."""
    var c = u32_ptr(c_at)
    var a = _operand[T](a_at)
    var b = _operand[T](b_at)
    var ea = u32_ptr(a_exponents_at)
    var eb = u32_ptr(b_exponents_at)
    var tasks = host_predict_task_count_work(m, min(m * n, 1 << 26) * min(k, 1 << 26) * _INT_STEP_WORK)
    var chunk = host_predict_chunk(m, tasks)

    def _part(task: Int) {
        imm c, imm a, imm b, imm m, imm n, imm k, imm a_si, imm a_sp, imm b_sp, imm b_sj, imm ea, imm eb, imm chunk
    }:
        var left = ea.unsafe_load(0)
        var right = eb.unsafe_load(0)
        for i in range(task * chunk, min((task + 1) * chunk, m)):  # parallel: this task's rows of C
            var into = c.unsafe_offset(i * n)
            var a_row = i * a_si
            comptime if ROWS:
                left = ea.unsafe_load(i)
            for j in range(n):
                comptime if ROWS:
                    right = eb.unsafe_load(j)
                into.unsafe_store(
                    j,
                    bitcast[DType.uint32](operand_int_cell[KIND, ROWS](a, b, left, right, a_row, a_sp, j * b_sj, b_sp, k)),
                )

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def int4_rows_pack_native(a: List[Int], p: List[Int]) raises -> Int:
    """Rows of float32 numbers to 4-bit codes, one exponent a row: addresses (codes, exponents, x), params (rows, cols);
    returns the element count. Each row is a tensor of its own to the pack, on whole bytes. The rows are the units, or,
    where a row alone has more tasks' work than there are rows, the elements of each row in turn."""
    operand_rows_check("quantize_int4", a, p, False)
    var rows = p[0]
    var cols = p[1]
    var bytes = operand_code_count(OPERAND_I4, cols)
    var tasks = max(host_predict_task_count_work(rows, rows * cols * _PACK_WORK), 1)
    if host_predict_task_count_work(cols, cols * _PACK_WORK) > tasks:
        for r in range(rows):  # driver-loop: over a few long rows, each packed over the host's cores
            operand_pack_host_run[OPERAND_I4, DType.uint8](
                a[0] + r * bytes, a[1] + 4 * r, a[2] + 4 * r * cols, cols, True
            )
        return rows * cols
    var codes = _bytes(a[0])
    var exponents = u32_ptr(a[1])
    var x = u32_ptr(a[2])
    var chunk = host_predict_chunk(rows, tasks)

    def _part(task: Int) {imm codes, imm exponents, imm x, imm rows, imm cols, imm bytes, imm chunk}:
        comptime SCAN = operand_scan(OPERAND_I4)
        for r in range(task * chunk, min((task + 1) * chunk, rows)):  # parallel: this task's rows
            var exponent = operand_scale[OPERAND_I4](operand_largest[SCAN](x, r * cols, cols))
            exponents.unsafe_store(r, exponent)
            operand_pack_run[OPERAND_I4](
                codes.unsafe_offset(r * bytes), x.unsafe_offset(r * cols), 0, cols, exponent, UInt32(0)
            )

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)
    return rows * cols


def int4_rows_unpack_native(a: List[Int], p: List[Int]) raises -> Int:
    """Rows of 4-bit codes to float32: addresses (values, codes, exponents), params (rows, cols); returns the element
    count. The runs of 32 elements of a row are the units, as the block conversions'."""
    operand_rows_check("dequantize_int4", a, p, False)
    var rows = p[0]
    var cols = p[1]
    var values = u32_ptr(a[0])
    var codes = _bytes(a[1])
    var exponents = u32_ptr(a[2])
    var bytes = operand_code_count(OPERAND_I4, cols)
    var across = mx_blocks(cols)
    var blocks = rows * across
    var tasks = host_predict_task_count_work(blocks, rows * cols * _UNPACK_WORK)
    var chunk = host_predict_chunk(blocks, tasks)

    def _part(task: Int) {
        imm values, imm codes, imm exponents, imm cols, imm bytes, imm across, imm blocks, imm chunk
    }:
        for u in range(task * chunk, min((task + 1) * chunk, blocks)):  # parallel: this task's runs
            var row = u // across
            var first = (u - row * across) * MX_BLOCK
            var into = values.unsafe_offset(row * cols)
            var source = codes.unsafe_offset(row * bytes)
            var exponent = exponents.unsafe_load(row)
            for col in range(first, min(first + MX_BLOCK, cols)):
                var pair = source.unsafe_load(col >> 1).cast[DType.uint32]()
                into.unsafe_store(col, bitcast[DType.uint32](operand_int4_value(pair, col & 1, exponent)))

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)
    return rows * cols


def int4_rows_gemm_native(a: List[Int], p: List[Int]) raises -> Int:
    """C[m x n] = Q_a . Q_b^T of rows of 4-bit codes, each operand codes with exponents or float32 numbers packed here
    (gemm/operand_cells.mojo `operand_rows_check` has the request); returns the cells."""
    operand_rows_check("matmul_int4", a, p, True)
    var bytes = p[2]
    var at: List[Int] = [a[1], a[2], a[3], a[4]]
    var codes = List[List[UInt8]]()
    var exponents = List[List[UInt32]]()
    for side in range(2):  # small-loop(the two operands)
        if p[3 + side] != 0:
            var made = List[UInt8](unsafe_uninit_length=max(p[side] * bytes, 8))
            var scales = List[UInt32](unsafe_uninit_length=p[side])
            _ = int4_rows_pack_native(
                [Int(made.unsafe_ptr()), Int(scales.unsafe_ptr()), a[1 + 2 * side]], [p[side], p[3 + side]]
            )
            at[2 * side] = Int(made.unsafe_ptr())
            at[2 * side + 1] = Int(scales.unsafe_ptr())
            codes.append(made^)
            exponents.append(scales^)
    operand_int_gemm_host_words[OPERAND_I4, DType.uint8, True](
        a[0], at[0], at[2], p[0], p[1], bytes, bytes, 1, 1, bytes, at[1], at[3]
    )
    _ = len(codes)  # read through their addresses above
    _ = len(exponents)
    return p[0] * p[1]


def _mx_rows_run[KA: Int, KB: Int](a: List[Int], p: List[Int]) raises:
    """The product of block-scaled rows with both elements known at compile time: each float32 operand packed whole by the
    block conversions' own run (gemm/host/mx_host.mojo), then THE product with the blocks' scales."""
    var bytes = p[2]
    var k = operand_row_elements(KA, bytes)
    var across = mx_blocks(k)
    var at: List[Int] = [a[1], a[2], a[3], a[4]]
    var held = List[List[UInt8]]()
    for side in range(2):  # small-loop(the two operands)
        if p[3 + side] != 0:
            var made = List[UInt8](unsafe_uninit_length=max(p[side] * bytes, 8))
            var scales = List[UInt8](unsafe_uninit_length=max(p[side] * across, 8))
            at[2 * side] = Int(made.unsafe_ptr())
            at[2 * side + 1] = Int(scales.unsafe_ptr())
            if side == 0:
                mx_pack_host_run[KA](at[0], at[1], a[1], p[0], p[3], True)
            else:
                mx_pack_host_run[KB](at[2], at[3], a[3], p[1], p[4], True)
            held.append(made^)
            held.append(scales^)
    operand_gemm_host_words[KA, KB, DType.uint8, DType.uint8, DType.uint8](
        a[0], at[0], at[2], p[0], p[1], k, k, 1, 1, k, at[1], at[3]
    )
    _ = len(held)  # read through their addresses above


def mx_rows_gemm_native(a: List[Int], p: List[Int]) raises -> Int:
    """The product of block-scaled rows by rows, C[m x n] = A . B^T, each operand codes with the scale bytes of its blocks or
    float32 numbers packed here (gemm/operand_cells.mojo `operand_rows_check` with `blocks` has the request, ROWS OF BLOCKS
    the definition); returns the cells. The elements are chosen once a call."""
    operand_rows_check("a block-scaled product", a, p, True, True)
    if p[5] == MX_E2M1:
        _mx_rows_run[MX_E2M1, MX_E2M1](a, p)
    elif p[5] == MX_E4M3:
        if p[6] == MX_E4M3:
            _mx_rows_run[MX_E4M3, MX_E4M3](a, p)
        else:
            _mx_rows_run[MX_E4M3, MX_E5M2](a, p)
    elif p[6] == MX_E4M3:
        _mx_rows_run[MX_E5M2, MX_E4M3](a, p)
    else:
        _mx_rows_run[MX_E5M2, MX_E5M2](a, p)
    return p[0] * p[1]


def _rounded_run[KIND: Int, T: DType](a: List[Int], p: List[Int]) raises:
    """A product of two float32 arrays rounded to the format KIND (codes of storage type T): each packed whole, then
    multiplied: what a layer of a multi-layer perceptron built with that operand format computes, through the same two
    functions. The codes and the two scale words live for the call."""
    var m = p[0]
    var n = p[1]
    var k = p[2]
    var strides = operand_strides(p[3], m, n, k)
    var left = List[UInt8](unsafe_uninit_length=max(operand_bytes(KIND, m * k), 8))
    var right = List[UInt8](unsafe_uninit_length=max(operand_bytes(KIND, n * k), 8))
    var left_at = Int(left.unsafe_ptr())
    var right_at = Int(right.unsafe_ptr())
    var scales = List[UInt32](length=2, fill=UInt32(0))
    var scales_at = Int(scales.unsafe_ptr())
    operand_pack_host_run[KIND, T](left_at, scales_at, a[1], m * k, True)
    operand_pack_host_run[KIND, T](right_at, scales_at + 4, a[2], n * k, True)
    comptime if operand_is_integer(KIND):
        operand_int_gemm_host_strides[KIND, T](
            a[0], left_at, right_at, m, n, k, strides[0], strides[1], strides[2], strides[3], Int(scales[0]),
            Int(scales[1]),
        )
    else:
        operand_gemm_host_strides[KIND, KIND, T, T](
            a[0], left_at, right_at, m, n, k, strides[0], strides[1], strides[2], strides[3], Int(scales[0]),
            Int(scales[1]),
        )
    _ = len(left)  # read and written through their addresses above
    _ = len(right)
    _ = len(scales)


def operand_product_native(a: List[Int], p: List[Int]) raises -> Int:
    """The product of two float32 arrays rounded to one operand format (lane w970): addresses (c, a, b), params (m, n,
    k, op, kind); returns the cells. The kind is chosen once a call."""
    operand_product_check("an operand-format product", a, p)
    if p[4] == MX_E2M1:
        _rounded_run[MX_E2M1, DType.uint8](a, p)
    elif p[4] == MX_F16:
        _rounded_run[MX_F16, DType.uint16](a, p)
    elif p[4] == OPERAND_BF16:
        _rounded_run[OPERAND_BF16, DType.uint16](a, p)
    elif p[4] == OPERAND_I8:
        _rounded_run[OPERAND_I8, DType.int8](a, p)
    elif p[4] == OPERAND_I4:
        _rounded_run[OPERAND_I4, DType.uint8](a, p)
    else:
        _rounded_run[OPERAND_I15, DType.int16](a, p)
    return p[0] * p[1]


def operand_unpack_host_run[ELEMENT: Int, T: DType](
    values_at: Int, codes_at: Int, count: Int, cols: Int, scale: Int
) raises:
    """The codes at `codes_at` of `count` elements, at the array's scale byte, into their float32 words at `values_at`.
    4-bit codes begin each row of `cols` elements on a byte; the runs of MX_BLOCK elements of the rows are then the units."""
    var values = u32_ptr(values_at)
    var codes = _operand[T](codes_at)
    var s = UInt32(scale)
    comptime if operand_kind_bits(ELEMENT) == 4:
        var held = operand_code_count(ELEMENT, cols)
        var across = mx_blocks(cols)
        var units = count // cols * across
        var row_tasks = host_predict_task_count_work(units, count * _UNPACK_WORK)
        var row_chunk = host_predict_chunk(units, row_tasks)

        def _rows(task: Int) {
            imm values, imm codes, imm cols, imm held, imm across, imm units, imm row_chunk, imm s
        }:
            for u in range(task * row_chunk, min((task + 1) * row_chunk, units)):  # parallel: this task's runs
                var row = u // across
                var first = (u - row * across) * MX_BLOCK
                var into = values.unsafe_offset(row * cols)
                var source = codes.unsafe_offset(row * held)
                for col in range(first, min(first + MX_BLOCK, cols)):
                    var pair = source.unsafe_load(col >> 1).cast[DType.uint32]()
                    into.unsafe_store(col, mx_unpack_value[ELEMENT](pair >> UInt32(4 * (col & 1)), s))

        if row_tasks <= 1:
            _rows(0)
        else:
            host_parallelize(_rows, row_tasks)
        return

    var tasks = host_predict_task_count_work(count, count * _UNPACK_WORK)
    var chunk = host_predict_chunk(count, tasks)

    def _part(task: Int) {imm values, imm codes, imm count, imm chunk, imm s}:
        for i in range(task * chunk, min((task + 1) * chunk, count)):  # parallel: this task's elements
            values.unsafe_store(i, mx_unpack_value[ELEMENT](codes.unsafe_load(i).cast[DType.uint32](), s))

    if tasks <= 1:
        _part(0)
    else:
        host_parallelize(_part, tasks)


def _gemm_right[KA: Int, TA: DType](a: List[Int], p: List[Int]) raises:
    """The product with the left operand's kind known at compile time: the right operand's chosen once a call."""
    if p[5] == MX_E4M3:
        fp8_gemm_host_run[KA, MX_E4M3, TA, DType.uint8](a[0], a[1], a[2], p[0], p[1], p[2], p[3], p[6], p[7])
    elif p[5] == MX_E5M2:
        fp8_gemm_host_run[KA, MX_E5M2, TA, DType.uint8](a[0], a[1], a[2], p[0], p[1], p[2], p[3], p[6], p[7])
    else:
        comptime if KA != FP8_F32:  # (two float32 operands were refused by `fp8_gemm_check`)
            fp8_gemm_host_run[KA, FP8_F32, TA, DType.uint32](a[0], a[1], a[2], p[0], p[1], p[2], p[3], p[6], p[7])


def fp8_gemm_native(a: List[Int], p: List[Int]) raises -> Int:
    """The product: addresses (c, a, b), params (m, n, k, op, a kind, b kind, a scale, b scale); returns the cells."""
    fp8_gemm_check("matmul_fp8", a, p)
    if p[4] == MX_E4M3:
        _gemm_right[MX_E4M3, DType.uint8](a, p)
    elif p[4] == MX_E5M2:
        _gemm_right[MX_E5M2, DType.uint8](a, p)
    else:
        _gemm_right[FP8_F32, DType.uint32](a, p)
    return p[0] * p[1]


def operand_pack_native(a: List[Int], p: List[Int]) raises -> Int:
    """To pack an array with one scale: addresses (codes, scale, x), params (count, element, saturate, and the elements of a
    row: gemm/operand_cells.mojo `operand_convert_check`); the scale is one uint32 word. Returns the element count."""
    var cols = operand_convert_check("an array's pack", a, p, True)
    if p[1] == MX_E4M3:
        operand_pack_host_run[MX_E4M3, DType.uint8](a[0], a[1], a[2], p[0], p[2] != 0)
    elif p[1] == MX_E5M2:
        operand_pack_host_run[MX_E5M2, DType.uint8](a[0], a[1], a[2], p[0], p[2] != 0)
    elif p[1] == MX_F16:
        operand_pack_host_run[MX_F16, DType.uint16](a[0], a[1], a[2], p[0], p[2] != 0)
    else:
        operand_pack_host_run[MX_E2M1, DType.uint8, True](a[0], a[1], a[2], p[0], True, cols)
    return p[0]


def operand_unpack_native(a: List[Int], p: List[Int]) raises -> Int:
    """To unpack an array with one scale: addresses (values, codes), params (count, element, scale, and the elements of a
    row); returns the element count."""
    var cols = operand_convert_check("an array's unpack", a, p, False)
    if p[1] == MX_E4M3:
        operand_unpack_host_run[MX_E4M3, DType.uint8](a[0], a[1], p[0], cols, p[2])
    elif p[1] == MX_E5M2:
        operand_unpack_host_run[MX_E5M2, DType.uint8](a[0], a[1], p[0], cols, p[2])
    elif p[1] == MX_F16:
        operand_unpack_host_run[MX_F16, DType.uint16](a[0], a[1], p[0], cols, p[2])
    else:
        operand_unpack_host_run[MX_E2M1, DType.uint8](a[0], a[1], p[0], cols, p[2])
    return p[0]
