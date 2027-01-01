# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BLOCKS OF ONE ROW COUNT PUT SIDE BY SIDE AS ONE CSR, ON THE DEVICE (lane w1108): a FeatureUnion's or a
ColumnTransformer's sparse answer (ensemble/csr_join.mojo `csr_join_slots`). A part is a CSR in three hand-off slots, or the
dense float32 rows of one slot, whose words that are not zero are its entries. Row i of the answer is row i of each part in
turn, a part's columns moved right by the columns before it, so each row's columns stay ascending. No part is made dense and
none comes home. The host form is ensemble/csr_join.mojo `csr_join_host`, whose words these are.

A part's `weight` multiplies its values: one float32 product a value, core/device_store.mojo `_store_cols_kernel`'s. A
stored value stays stored whatever the product is; a dense word is an entry when its product is not zero.

Two launches a part (its rows counted; its entries copied from each row's running place on, a thread a row in both), one
whole-device prefix sum and two waits a call. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer
from std.memory import bitcast

from core.device_fold import device_exclusive_scan_total, scan_total_blocks
from core.xp_dev_sparse import CSR_JOIN_DENSE, CSR_JOIN_PART_WORDS, CSR_JOIN_ROWS
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


@always_inline
def _weighed(word: UInt32, weight: Float32, scale: Int32) -> UInt32:
    """The word, or with `scale` its float32 product with the part's weight."""
    if scale == 0:
        return word
    return bitcast[DType.uint32](bitcast[DType.float32](word) * weight)


@always_inline
def _zero(word: UInt32) -> Bool:
    """A float32 zero of either sign (its bits: a subnormal is an entry on every device)."""
    return (word & UInt32(0x7FFFFFFF)) == UInt32(0)


def csr_join_count_kernel(starts: _I32P, n: Int64, first: Int32, sizes: _I32P):
    """One thread a row: a CSR part's entries of it, added to the row's count (the first part's begin it)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var held = starts[unsafe_offset=i + 1] - starts[unsafe_offset=i]
        sizes[unsafe_offset=i] = held if first != 0 else sizes[unsafe_offset=i] + held
        i += Int(grid_dim.x) * Int(block_dim.x)


def csr_join_dense_count_kernel(words: _U32P, n: Int64, d: Int64, weight: Float32, scale: Int32, first: Int32, sizes: _I32P):
    """One thread a row: a dense part's words of it that are not zero, added to the row's count."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var held = Int32(0)
        for c in range(Int(d)):
            if not _zero(_weighed(words[unsafe_offset=i * Int(d) + c], weight, scale)):
                held += Int32(1)
        sizes[unsafe_offset=i] = held if first != 0 else sizes[unsafe_offset=i] + held
        i += Int(grid_dim.x) * Int(block_dim.x)


def csr_join_copy_kernel(starts: _I32P, columns: _I32P, values: _U32P, n: Int64, offset: Int32, weight: Float32,
                         scale: Int32, first: Int32, new_starts: _I32P, places: _I32P, new_columns: _I32P,
                         new_values: _U32P):
    """One thread a row: a CSR part's entries of it, in stored order, from the row's place on, which moves past them."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var begin = Int(starts[unsafe_offset=i])
        var held = Int(starts[unsafe_offset=i + 1]) - begin
        var at = Int(new_starts[unsafe_offset=i]) if first != 0 else Int(places[unsafe_offset=i])
        for e in range(held):
            new_columns[unsafe_offset=at + e] = columns[unsafe_offset=begin + e] + offset
            new_values[unsafe_offset=at + e] = _weighed(values[unsafe_offset=begin + e], weight, scale)
        places[unsafe_offset=i] = Int32(at + held)
        i += Int(grid_dim.x) * Int(block_dim.x)


def csr_join_dense_copy_kernel(words: _U32P, n: Int64, d: Int64, offset: Int32, weight: Float32, scale: Int32,
                               first: Int32, new_starts: _I32P, places: _I32P, new_columns: _I32P, new_values: _U32P):
    """One thread a row: a dense part's words of it that are not zero, from the row's place on, which moves past them."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var at = Int(new_starts[unsafe_offset=i]) if first != 0 else Int(places[unsafe_offset=i])
        for c in range(Int(d)):
            var word = _weighed(words[unsafe_offset=i * Int(d) + c], weight, scale)
            if not _zero(word):
                new_columns[unsafe_offset=at] = Int32(c) + offset
                new_values[unsafe_offset=at] = word
                at += 1
        places[unsafe_offset=i] = Int32(at)
        i += Int(grid_dim.x) * Int(block_dim.x)


def csr_join_device(p: List[Int], made_at: Int) raises -> Int:
    """p = [n, parts, then CSR_JOIN_PART_WORDS integers a part: kind, starts, columns, values, cols, stored, weight bits]
    (core/xp_dev_sparse.mojo XP_DEV_CSR_JOIN). Three fresh slots, whose ids go into the three int64 words at `made_at`, and
    the number of their entries. The caller frees them."""
    var n = p[0]
    var parts = p[1]
    if n < 1 or n > 2147483646 or parts < 1 or made_at == 0 or len(p) != 2 + CSR_JOIN_PART_WORDS * parts:
        raise Error("x_prep: a sparse join needs a row, a part and the integers of each part")
    # the most entries the parts can have: below 2^32 a sum past int32 shows as a negative total
    var most = 0
    for j in range(parts):  # small-loop(the parts: a handful)
        var at = 2 + CSR_JOIN_PART_WORDS * j
        most += p[at + 5] if p[at] == CSR_JOIN_ROWS else n * p[at + 4]
    if most > 4294967295:
        raise Error("ValueError: the blocks of a sparse answer hold more than 2^32 - 1 words together")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = List[DeviceBuffer[DType.float32]]()  # the parts' slots, referenced until the last wait
    var starts = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(n))
    for j in range(parts):  # driver-loop: over the parts (one launch each: a row's count is their sum)
        var at = 2 + CSR_JOIN_PART_WORDS * j
        var first = Int32(1 if j == 0 else 0)
        if p[at] == CSR_JOIN_ROWS:
            var from_starts = store[]._held(p[at + 1], n + 1)
            ctx.enqueue_function[csr_join_count_kernel](
                from_starts.unsafe_ptr().unsafe_bitcast[Int32](), Int64(n), first, starts.unsafe_ptr(),
                grid_dim=_grid(n), block_dim=_TPB)
            held.append(from_starts^)
        elif p[at] == CSR_JOIN_DENSE:
            var weight = bitcast[DType.float32](UInt32(p[at + 6]))
            var words = store[]._held(p[at + 1], n * p[at + 4])
            ctx.enqueue_function[csr_join_dense_count_kernel](
                words.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), Int64(p[at + 4]), weight,
                Int32(1 if weight != Float32(1.0) else 0), first, starts.unsafe_ptr(), grid_dim=_grid(n), block_dim=_TPB)
            held.append(words^)
        else:
            raise Error("x_prep: a sparse join's part is of no kind " + String(p[at]))
    device_exclusive_scan_total(ctx, starts, n, sums)
    var total = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=starts.create_sub_buffer[DType.int32](n, 1))
    ctx.synchronize()
    _ = sums^
    var entries = Int(total.unsafe_ptr()[unsafe_offset=0])
    _ = total^
    if entries < 0:
        raise Error("ValueError: the blocks of a sparse answer store more than 2^31 - 1 entries together (int32 offsets)")
    var places = ctx.enqueue_create_buffer[DType.int32](n)
    var made = List[Int]()
    try:
        made.append(store[].create(ctx, n + 1))
        made.append(store[].create(ctx, max(entries, 1)))
        made.append(store[].create(ctx, max(entries, 1)))
        store[].copy_from(ctx, made[0], starts.create_sub_buffer[DType.float32](0, n + 1), n + 1)
        var into_columns = store[]._held(made[1], 1)
        var into_values = store[]._held(made[2], 1)
        var offset = 0
        for j in range(parts if entries > 0 else 0):  # driver-loop: over the parts (each goes behind the one before)
            var at = 2 + CSR_JOIN_PART_WORDS * j
            var first = Int32(1 if j == 0 else 0)
            var weight = bitcast[DType.float32](UInt32(p[at + 6]))
            var scale = Int32(1 if weight != Float32(1.0) else 0)
            if p[at] == CSR_JOIN_ROWS:
                var from_columns = store[]._held(p[at + 2], 1)
                var from_values = store[]._held(p[at + 3], 1)
                ctx.enqueue_function[csr_join_copy_kernel](
                    held[j].unsafe_ptr().unsafe_bitcast[Int32](), from_columns.unsafe_ptr().unsafe_bitcast[Int32](),
                    from_values.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), Int32(offset), weight, scale, first,
                    starts.unsafe_ptr(), places.unsafe_ptr(), into_columns.unsafe_ptr().unsafe_bitcast[Int32](),
                    into_values.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=_grid(n), block_dim=_TPB)
                held.append(from_columns^)
                held.append(from_values^)
            else:
                ctx.enqueue_function[csr_join_dense_copy_kernel](
                    held[j].unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), Int64(p[at + 4]), Int32(offset), weight,
                    scale, first, starts.unsafe_ptr(), places.unsafe_ptr(),
                    into_columns.unsafe_ptr().unsafe_bitcast[Int32](), into_values.unsafe_ptr().unsafe_bitcast[UInt32](),
                    grid_dim=_grid(n), block_dim=_TPB)
            offset += p[at + 4]
        ctx.synchronize()
        _ = into_columns^
        _ = into_values^
    except error:
        for k in range(len(made)):  # small-loop(the slots made)
            store[].free(ctx, made[k])
        raise error^
    _ = places^  # every buffer stays referenced past the launch that reads it
    _ = starts^
    _ = len(held)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=made_at)
    for k in range(3):  # small-loop(the three slots' ids)
        ids[unsafe_offset=k] = Int64(made[k])
    return entries
