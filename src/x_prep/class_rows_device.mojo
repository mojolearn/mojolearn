# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROWS OF ONE CLASS, TAKEN OUT OF A HAND-OFF SLOT ON THE DEVICE (audit w1073a): the rows of a slot whose int32 code in
a second slot is the one asked, in their own order, in a slot of their own. A fit that fits an estimator on each class's rows
(naive_bayes/discriminant_member.mojo `_estimator_covariances`) asks once a class; the rows and the codes cross the bus once,
whatever the classes, and one count a class comes home. Three launches (the rows marked, a whole-device prefix sum of the
marks, the words copied: a thread a word) and two waits a call. Words are moved, never computed. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


def class_rows_mark_kernel(codes: _I32P, code: Int32, n: Int64, marks: _I32P):
    """One thread a row: 1 for a row of the class."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while r < Int(n):
        marks[unsafe_offset=r] = Int32(1) if codes[unsafe_offset=r] == code else Int32(0)
        r += Int(grid_dim.x) * Int(block_dim.x)


def class_rows_take_kernel(src: _U32P, codes: _I32P, code: Int32, places: _I32P, d: Int64, words: Int64, dst: _U32P):
    """One thread a word of the source: a word of a row of the class goes to its row's place."""
    var w = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while w < Int(words):
        var r = w // Int(d)
        if codes[unsafe_offset=r] == code:
            dst[unsafe_offset=Int(places[unsafe_offset=r]) * Int(d) + w - r * Int(d)] = src[unsafe_offset=w]
        w += Int(grid_dim.x) * Int(block_dim.x)


def _grid(units: Int) -> Int:
    return max(1, min((units + _TPB - 1) // _TPB, _MAX_BLOCKS))


def class_rows_device(src: Int, n: Int, d: Int, codes: Int, code: Int, count_at: Int) raises -> Int:
    """The slot of the rows of slot `src` (n x d words) whose code in slot `codes` (n int32 words) is `code`; how many they
    are, an int32, at the host address `count_at`. None: -1 and no slot. The caller frees it."""
    if n < 1 or d < 1 or n > 2147483646 or count_at == 0:
        raise Error("x_prep: the rows of a class need rows, columns and at most 2^31 - 2 rows")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var rows = store[]._held(src, n * d)
    var labels = store[]._held(codes, n)
    var places = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(n))
    var asked = Int32(code)
    ctx.enqueue_function[class_rows_mark_kernel](
        labels.unsafe_ptr().unsafe_bitcast[Int32](), asked, Int64(n), places.unsafe_ptr(), grid_dim=_grid(n),
        block_dim=_TPB)
    device_exclusive_scan_total(ctx, places, n, sums)
    var host_count = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=count_at)
    ctx.enqueue_copy(dst_ptr=host_count, src_buf=places.create_sub_buffer[DType.int32](n, 1))
    ctx.synchronize()
    _ = sums^
    var count = Int(host_count[unsafe_offset=0])
    if count == 0:
        return -1
    var slot = store[].create(ctx, count * d)
    try:
        var into = store[]._held(slot, count * d)
        ctx.enqueue_function[class_rows_take_kernel](
            rows.unsafe_ptr().unsafe_bitcast[UInt32](), labels.unsafe_ptr().unsafe_bitcast[Int32](), asked,
            places.unsafe_ptr(), Int64(d), Int64(n * d), into.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=_grid(n * d),
            block_dim=_TPB)
        ctx.synchronize()
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = places^  # every buffer stays referenced past the launch that reads it
    _ = labels^
    _ = rows^
    return slot
