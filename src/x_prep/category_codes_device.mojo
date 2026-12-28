# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A TABLE'S CATEGORICAL COLUMNS AS A FITTED MAP'S CODES, on the device (lane w833, 2026-12-24): what
core/category_map.mojo `category_apply_column` does to a host table, for the rows of a hand-off slot. The key of a value
and the search of the map are that module's own bodies (`category_key_f32`, `category_code_of`), so the codes are the
host column's: a value the fit did not see takes the unseen code. One upload of the map, one device copy of the rows, one
launch a categorical column (a thread a row), one wait."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.category_map import (
    CategoryKeyPtr, category_block_columns, category_block_count, category_block_feature, category_code_of,
    category_key_f32,
)
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535


def category_codes_kernel(rows: MutPointer[Float32, MutUntrackedOrigin], keys: CategoryKeyPtr, count: Int64, n: Int64,
                          d: Int64, column: Int64):
    """One thread a row: the row's value of `column` becomes its code among the `count` ascending `keys`."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while r < Int(n):
        var at = r * Int(d) + Int(column)
        rows[unsafe_offset=at] = Float32(category_code_of(keys, Int(count), category_key_f32(rows[unsafe_offset=at])))
        r += Int(grid_dim.x) * Int(block_dim.x)


def category_codes_device(src: Int, n: Int, d: Int, map_words: Int, map_at: Int) raises -> Int:
    """A fresh slot holding slot `src`'s n x d float32 rows with the categorical columns of the fitted map at the host
    address `map_at` (`map_words` uint64 words, core/category_map.mojo's stored form) as their codes. The caller frees
    it."""
    if n < 1 or d < 1 or map_at == 0:
        raise Error("x_prep: category codes need rows and a fitted map")
    var block = CategoryKeyPtr(unsafe_from_address=map_at)
    var columns = category_block_columns(block, map_words, d)
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var made = store[].create(ctx, n * d)
    try:
        var rows = store[]._held(made, n * d)
        store[].copy_into(ctx, src, rows, 0, n * d)
        var keys = ctx.enqueue_create_buffer[DType.uint64](map_words)
        ctx.enqueue_copy(dst_buf=keys, src_ptr=block)
        var at = 2 + 2 * columns
        for c in range(columns):  # driver-loop: over the categorical columns (one launch each)
            var count = category_block_count(block, c)
            ctx.enqueue_function[category_codes_kernel](
                rows.unsafe_ptr(), keys.unsafe_ptr().unsafe_offset(at), Int64(count), Int64(n), Int64(d),
                Int64(category_block_feature(block, c)),
                grid_dim=max(1, min((n + _TPB - 1) // _TPB, _MAX_BLOCKS)), block_dim=_TPB)
            at += count
        ctx.synchronize()  # the reader copies the slot on its own context
        _ = rows^
        _ = keys^
    except error:
        store[].free(ctx, made)
        raise error^
    return made
