# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""long_frame OF ARRAYS LENT ON THE DEVICE (formats/single_cell_entry.mojo `_long_frame`): the three columns that
formats/single_cell_names.mojo `long_frame_into` lays out on the host, laid out where the table lies, one thread a cell. No
number is computed: each is copied in its own dtype. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.device_lent import device_answer_end, device_view, lent_words
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx

comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _TPB = 256


def long_cells_kernel(bins: _U32P, bins_dst: _U32P, rows_dst: _I64P, cells: Int64, cols: Int64, words: Int32):
    """One cell a thread: the bin of its column (`words` 4-byte words) and its row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(cells):
        return
    var r = i // Int(cols)
    var c = i - r * Int(cols)
    rows_dst[unsafe_offset=i] = Int64(r)
    for w in range(Int(words)):
        bins_dst[unsafe_offset=i * Int(words) + w] = bins[unsafe_offset=c * Int(words) + w]


def long_frame_there(values: Int, values_lent: Bool, values_dtype: Int, bins: Int, bins_lent: Bool, bins_dtype: Int,
                     rows: Int, cols: Int, bins_dst: Int, rows_dst: Int, values_dst: Int) raises:
    """The three columns of the rows x cols >= 1 cells into the device answers. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var cells = rows * cols
        var each = 2 if bins_dtype == MEMBER_F64 else 1
        var own = 2 if values_dtype == MEMBER_F64 else 1
        var given = lent_words[DType.uint32](ctx, bins, cols * each, bins_lent)
        var bins_to = device_view[DType.uint32](ctx, bins_dst, cells * each)
        var rows_to = device_view[DType.int64](ctx, rows_dst, cells)
        ctx.enqueue_function[long_cells_kernel](
            given.unsafe_ptr(), bins_to.unsafe_ptr(), rows_to.unsafe_ptr(), Int64(cells), Int64(cols), Int32(each),
            grid_dim=(cells + _TPB - 1) // _TPB, block_dim=_TPB)
        device_answer_end(ctx, bins_dst, cells, bins_dtype, False)
        var table = lent_words[DType.uint32](ctx, values, cells * own, values_lent)
        var values_to = device_view[DType.uint32](ctx, values_dst, cells * own)
        ctx.enqueue_copy(dst_buf=values_to, src_buf=table)
        device_answer_end(ctx, values_dst, cells, values_dtype)  # (the call's one wait)
        _ = given^
        _ = bins_to^
        _ = rows_to^
        _ = table^
        _ = values_to^
