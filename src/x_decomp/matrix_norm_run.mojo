# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NUMPY'S NORM ORDERS OVER THE ONE NORM BODY (audit w530-t13a, 2026-12-20; AGENTS.md "One body per operation"). The
reductions `linalg.norm` (gemm/linalg_fn_entry.mojo `_norm`, the linalg table) and `linalg.cond` (x_decomp/fn_entry.mojo
`_cond`, the decomposition table, where linalg.inv's route gives it the inverse) both take, written once here:

  norm_reduce_into   the x_decomp table's XD_NORM (x_decomp/norm_cell.mojo: the GEMM profile's leaf and tree, the host
                     column's loop or a GPU column's kernels) over host words, with numpy's answer for a reduction over
                     no element (0, inf for p < 0, the minimum refused in numpy's words)
  norm_svd_values    the svdvals body (the linalg table's LIN_OP_SVDVALS, linalg.svdvals' op 15): numpy's
                     svd(compute_uv=False), a wide matrix through its transpose
  matrix_norms       numpy.linalg.norm's matrix branch over a stack of C-order matrices: None / 'fro' / 'f' one
                     XD_NORM over both axes; 1 / -1 the column sums then their max / min; inf / -inf the row sums then
                     their max / min; 2 / -2 / 'nuc' each matrix's singular values then the largest, the smallest or
                     their sum

Each caller hands over the column's two tables as EntryRefs (the x_decomp table and the linalg table its route rows
name) and keeps every address alive; nothing here owns a kit, a device buffer or a Python object. Moved here from
gemm/linalg_fn_entry.mojo (`_matrix_norms`, `_norm_reduce_into`, `_norm_svd_values`, `_matrix_ord_ok`, the ord words)
by the audit, statement for statement, so that cond stops carrying its own copy of the inverse and both functions call
one body. Once per call or per matrix of a stack: the loops over the data are the tables'.
"""
from std.memory import bitcast
from core.entry_table import EntryRef, entry_ref_call
from x_decomp.descriptor_schema import XD_NORM
from x_decomp.linalg_ops_kit_run import LinKit
from x_decomp.linalg_ops_lowbit_run import LIN_OP_SVDVALS
from x_decomp.norm_cell import NORM_SUMSQ, NORM_SUMABS, NORM_MAXABS, NORM_MINABS, NORM_POWP

comptime MN_F32P = MutPointer[Float32, MutUntrackedOrigin]

#: numpy's ord forms as the schema packs them (linalg.json norm / cond: the union's code word)
comptime NORM_ORD_NONE = 0
comptime NORM_ORD_NUMBER = 1
comptime NORM_ORD_FRO = 2
comptime NORM_ORD_NUC = 3
comptime NORM_ORD_F = 4


def norm_inf64() -> Float64:
    """+inf as a float64 (numpy's inf, the ord value of the max norm)."""
    return bitcast[DType.float64](UInt64(0x7FF0000000000000))


def norm_empty_value(kind: Int, p: Float32) -> Float32:
    """The value of a norm over no element: 0, except (sum of nothing)^(1/p) = inf for p < 0 (numpy's `0 ** (1/p)`)."""
    if kind == NORM_POWP and p < Float32(0):
        return bitcast[DType.float32](UInt32(0x7F800000))
    return Float32(0)


def norm_min_empty() raises:
    raise Error("ValueError: zero-size array to reduction operation minimum which has no identity")


def norm_reduce_into(
    xd: EntryRef, x: Int, dst: MN_F32P, outer: Int, length: Int, inner: Int, kind: Int, p: Float32
) raises:
    """XD_NORM of the (outer, length, inner) words at host address x into dst (outer x inner values); a reduction
    over no element answers its empty value, and a minimum over none is refused in numpy's words."""
    var count = outer * inner
    if count <= 0:
        return
    if length <= 0:
        if kind == NORM_MINABS:
            norm_min_empty()
        var v = norm_empty_value(kind, p)
        for i in range(count):  # small-loop(the outputs of an empty reduction: no element was read)
            dst[unsafe_offset=i] = v
        return
    var floats: List[Float64] = [Float64(p)]
    _ = entry_ref_call(xd, XD_NORM, [x, Int(dst)], [outer, length, inner, kind], floats)


def norm_svd_values(lin: EntryRef, x: Int, rows: Int, cols: Int, var values: List[Float32]) raises -> List[Float32]:
    """The min(rows, cols) singular values of the rows x cols matrix at host address x, descending: the svdvals body
    (the linalg table's LIN_OP_SVDVALS; a wide matrix through its transpose), numpy's svd(compute_uv=False)."""
    var params: List[Int] = [rows, cols]
    if rows < cols:
        params = [cols, rows, 1]
    _ = entry_ref_call(lin, LIN_OP_SVDVALS, [x, Int(values.unsafe_ptr())], params, List[Float64]())
    return values^


def matrix_ord_ok(ord_form: Int, ordv: Float64) -> Bool:
    """numpy's matrix orders: None, 'fro' (and 'f'), 'nuc', 2, -2, 1, -1, inf, -inf."""
    var is_number = ord_form == NORM_ORD_NUMBER
    return (ord_form == NORM_ORD_NONE or ord_form == NORM_ORD_FRO or ord_form == NORM_ORD_F
            or ord_form == NORM_ORD_NUC or (is_number and (ordv == 2.0 or ordv == -2.0 or ordv == 1.0
            or ordv == -1.0 or ordv == norm_inf64() or ordv == -norm_inf64())))


def matrix_norms(
    xd: EntryRef, lin: EntryRef, x: Int, stack: Int, rows: Int, cols: Int, ord_form: Int, ordv: Float64,
    out_at: MN_F32P,
) raises:
    """The matrix norm of each of the `stack` C-order rows x cols matrices at host address x into out_at[0 ..
    stack) (numpy.linalg.norm's matrix branch): 'fro' one XD_NORM over both axes; 1 / -1 the column sums then their
    max / min; inf / -inf the row sums then their max / min; 2 / -2 / 'nuc' each matrix's singular values (the svdvals
    body) then the largest, the smallest or their sum (XD_NORM). numpy's max takes initial=0 (an empty maximum is 0);
    its min has none (refused)."""
    var is_number = ord_form == NORM_ORD_NUMBER
    if ord_form == NORM_ORD_NONE or ord_form == NORM_ORD_FRO or ord_form == NORM_ORD_F:
        norm_reduce_into(xd, x, out_at, stack, rows * cols, 1, NORM_SUMSQ, Float32(0))
    elif is_number and (ordv == 1.0 or ordv == -1.0 or ordv == norm_inf64() or ordv == -norm_inf64()):
        var by_cols = ordv == 1.0 or ordv == -1.0
        var width = cols if by_cols else rows
        var sums = List[Float32](length=max(stack * width, 1), fill=Float32(0))
        var sums_at = MN_F32P(unsafe_from_address=Int(sums.unsafe_ptr()))
        if by_cols:
            # numpy: add.reduce(abs(x), axis=row_axis), then its max / min over the column axis
            norm_reduce_into(xd, x, sums_at, stack, rows, cols, NORM_SUMABS, Float32(0))
        else:
            norm_reduce_into(xd, x, sums_at, stack * rows, cols, 1, NORM_SUMABS, Float32(0))
        var kind = NORM_MAXABS if ordv > 0.0 else NORM_MINABS
        norm_reduce_into(xd, Int(sums_at), out_at, stack, width, 1, kind, Float32(0))
        _ = len(sums)  # read through its address above
    else:
        # 2, -2, 'nuc': each matrix's singular values (the svdvals body), then max, min or their sum
        var k = min(rows, cols)
        for b in range(stack):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
            if k == 0:
                if is_number and ordv == -2.0:
                    norm_min_empty()
                out_at[unsafe_offset=b] = Float32(0)
                continue
            var values = norm_svd_values(lin, x + b * rows * cols * 4, rows, cols,
                                         List[Float32](length=k, fill=Float32(0)))
            if ord_form == NORM_ORD_NUC:
                var total = List[Float32](length=1, fill=Float32(0))
                var total_at = MN_F32P(unsafe_from_address=Int(total.unsafe_ptr()))
                norm_reduce_into(xd, Int(values.unsafe_ptr()), total_at, 1, k, 1, NORM_SUMABS, Float32(0))
                out_at[unsafe_offset=b] = total_at[unsafe_offset=0]
                _ = len(total)  # written through its address above (AGENTS.md part 6)
            elif ordv == 2.0:
                out_at[unsafe_offset=b] = values[0]
            else:
                out_at[unsafe_offset=b] = values[k - 1]
            _ = len(values)


def matrix_norms_there(
    mut kit: LinKit, x: Int, stack: Int, rows: Int, cols: Int, ord_form: Int, ordv: Float64
) raises -> Int:
    """`matrix_norms` of a device matrix of the kit holding the stack's words (rows, cols >= 1): the 1 x stack norms, on
    the device, by the same reductions and the same svdvals body (lane w890)."""
    var is_number = ord_form == NORM_ORD_NUMBER
    if ord_form == NORM_ORD_NONE or ord_form == NORM_ORD_FRO or ord_form == NORM_ORD_F:
        return kit.norm(x, stack, rows * cols, 1, NORM_SUMSQ)
    if is_number and (ordv == 1.0 or ordv == -1.0 or ordv == norm_inf64() or ordv == -norm_inf64()):
        var kind = NORM_MAXABS if ordv > 0.0 else NORM_MINABS
        if ordv == 1.0 or ordv == -1.0:
            var by_column = kit.norm(x, stack, rows, cols, NORM_SUMABS)
            return kit.norm(by_column, stack, cols, 1, kind)
        var by_row = kit.norm(x, stack * rows, cols, 1, NORM_SUMABS)
        return kit.norm(by_row, stack, rows, 1, kind)
    # 2, -2, 'nuc'
    var k = min(rows, cols)
    var words = kit.reshape(x, stack, rows * cols)
    var made = kit.device_output(1, stack)
    for b in range(stack):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var one = words
        if stack > 1:
            var index = kit.constant(Float32(b))
            one = kit.take_rows(words, index)
        var matrix = kit.reshape(one, rows, cols)
        var values = kit.svdvals(matrix)
        var value = values
        if ord_form == NORM_ORD_NUC:
            value = kit.norm(values, 1, k, 1, NORM_SUMABS)
        elif k > 1:
            var at = 0 if ordv == 2.0 else k - 1
            value = kit.take_cols(values, at, at + 1)
        kit.place(made, value, b)
    return made
