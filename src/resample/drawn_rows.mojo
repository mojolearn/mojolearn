# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weighted and the stratified draw of rows on the device (resample/draw_cells.mojo, whose bodies these kernels run one
thread a node, a position or a slot), then the gather every resample ends with (resample/estimator.mojo
`_resample_rows_gather`). The draw is the library's counter-based stream (core/resample_index_map.mojo), one word a position, so
its order is fixed whatever runs it. No row, weight or code comes home inside the operation: only one word, the weights' scale,
or the places where the classes start, from which the host shares the slots over the classes (a decision over the classes,
`stratified_firsts`). Weights that lie on the device are read there. The caller's labels are host values, coded where they are admitted (resample/stratify_codes.mojo).

CARE: once per call. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import ceildiv
from core.device_lent import lent_words
from core.hostptr import i32_ptr
from core.neural_context import process_ctx
from core.resample_index_map import (
    RESAMPLE_KIND_UTILS_PERMUTE, RESAMPLE_KIND_UTILS_REPLACE, draw_permutation_key, key_hi, key_join, key_lo, resample_key,
    utils_validate,
)
from core.transfer import transfer_download_list
from resample.draw_cells import (
    DRAWN_LENT, DRAWN_STRATIFIED, I32P, I64P, U64P, class_key, class_start, stratified_firsts, stratified_row, tree_counts, tree_node,
    tree_plan, tree_words, weight_places, weighted_row, weights_refused,
)
from resample.estimator import _permutation_order_device, _resample_rows_gather
from resample.resample_store import RESAMPLE_CTX_SLOT

comptime _TPB = 256


from core.launch_words import launch_tid as _id


@always_inline
def _grid(count: Int) -> Int:
    return ceildiv(max(count, 1), _TPB)


def _tree_kernel[FIXED: Bool, LEAF: Bool](tree: U64P, weights: U64P, src: Int64, dst: Int64, children: Int64, nodes: Int32,
                                          top: Int32, places: Int32):
    var i = _id()
    if i < Int(nodes):
        tree_node[FIXED, LEAF](i, tree, weights, Int(src), Int(dst), Int(children), Int(top), Int(places))


def _weighted_kernel(rows: I32P, tree: U64P, weights: U64P, plan: I64P, lo: Int32, hi: Int32, count: Int32, top: Int32,
                     places: Int32):
    var i = _id()
    if i < Int(count):
        rows.unsafe_store(i, weighted_row(key_join(lo, hi), i, tree, weights, plan, Int(top), Int(places)))


def _word_kernel(keys: U64P, lo: Int32, hi: Int32, count: Int32):
    """Each place's random word, the order `_permutation_order_device` sorts by."""
    var i = _id()
    if i < Int(count):
        keys.unsafe_store(i, draw_permutation_key(key_join(lo, hi), 0, i))


def _rank_kernel(ranks: I32P, order: I32P, count: Int32):
    var i = _id()
    if i < Int(count):
        ranks.unsafe_store(Int(order.unsafe_load(i)), Int32(i))


def _class_key_kernel[RANKED: Bool](keys: U64P, codes: I32P, ranks: I32P, count: Int32):
    var i = _id()
    if i < Int(count):
        comptime if RANKED:
            keys.unsafe_store(i, class_key(codes.unsafe_load(i), Int(ranks.unsafe_load(i))))
        else:
            keys.unsafe_store(i, class_key(codes.unsafe_load(i), i))


def _start_kernel(starts: I32P, order: I32P, codes: I32P, count: Int32):
    var i = _id()
    if i < Int(count):
        class_start(i, order, codes, starts)


def _slot_kernel[REPLACE: Bool](chosen: I32P, order: I32P, starts: I32P, firsts: I32P, classes: Int32, lo: Int32, hi: Int32,
                                count: Int32):
    var o = _id()
    if o < Int(count):
        chosen.unsafe_store(o, stratified_row(key_join(lo, hi), o, order, starts, firsts, Int(classes), REPLACE))


def _shuffled_kernel(rows: I32P, chosen: I32P, order: I32P, count: Int32):
    var o = _id()
    if o < Int(count):
        rows.unsafe_store(o, chosen.unsafe_load(Int(order.unsafe_load(o))))


def _level[FIXED: Bool](ctx: DeviceContext, mut tree: DeviceBuffer[DType.uint64], mut weights: DeviceBuffer[DType.uint64],
                        leaf: Bool, src: Int, dst: Int, children: Int, nodes: Int, top: Int, places: Int) raises:
    if leaf:
        ctx.enqueue_function[_tree_kernel[FIXED, True]](
            tree.unsafe_ptr(), weights.unsafe_ptr(), Int64(src), Int64(dst), Int64(children), Int32(nodes), Int32(top),
            Int32(places), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))
    else:
        ctx.enqueue_function[_tree_kernel[FIXED, False]](
            tree.unsafe_ptr(), weights.unsafe_ptr(), Int64(src), Int64(dst), Int64(children), Int32(nodes), Int32(top),
            Int32(places), grid_dim=(_grid(nodes), 1, 1), block_dim=(_TPB, 1, 1))


def _tree[FIXED: Bool](ctx: DeviceContext, mut tree: DeviceBuffer[DType.uint64], mut weights: DeviceBuffer[DType.uint64],
                       counts: List[Int], plan: List[Int64], top: Int, places: Int) raises:
    """Every level above the weights, one launch each."""
    for k in range(1, len(counts)):  # driver-loop: over the tree's levels (at most six)
        _level[FIXED](ctx, tree, weights, k == 1, Int(plan[2 * k]), Int(plan[2 + 2 * k]), counts[k - 1], counts[k], top, places)


def _weighted(ctx: DeviceContext, mut rows: DeviceBuffer[DType.int32], n: Int, count: Int, seed: UInt64, rule: Int,
              lent: Bool) raises:
    """The rows of a weighted draw into `rows`; `rule` the address of the caller's n binary64 weights (`lent`: on the device, read
    where they lie)."""
    var counts = tree_counts(n)
    var plan = tree_plan(counts)
    var words = tree_words(counts)
    var weights = lent_words[DType.uint64](ctx, rule, n, lent)
    var tree = ctx.enqueue_create_buffer[DType.uint64](words)
    _tree[False](ctx, tree, weights, counts, plan, 0, 0)
    var root = tree.create_sub_buffer[DType.uint64](words - 1, 1)
    var found = transfer_download_list[DType.uint64](ctx, root, 1)
    _ = root^
    weights_refused(found[0])
    var top = Int(found[0])
    var places = weight_places(n)
    _tree[True](ctx, tree, weights, counts, plan, top, places)
    var walk = ctx.enqueue_create_buffer[DType.int64](len(plan))
    ctx.enqueue_copy(dst_buf=walk, src_ptr=plan.unsafe_ptr())
    var key = resample_key(seed, RESAMPLE_KIND_UTILS_REPLACE)
    ctx.enqueue_function[_weighted_kernel](
        rows.unsafe_ptr(), tree.unsafe_ptr(), weights.unsafe_ptr(), walk.unsafe_ptr(), key_lo(key), key_hi(key), Int32(count),
        Int32(top), Int32(places), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.synchronize()  # the copies read host lists and the launches buffers that end here
    _ = len(plan)
    _ = weights^
    _ = tree^
    _ = walk^


def _sorted(ctx: DeviceContext, n: Int, mut keys: DeviceBuffer[DType.uint64]) raises -> DeviceBuffer[DType.int32]:
    """The places 0 .. n - 1 in the order of their keys. Waits."""
    var a = ctx.enqueue_create_buffer[DType.int32](n)
    var b = ctx.enqueue_create_buffer[DType.int32](n)
    var in_a = _permutation_order_device(ctx, n, keys, a, b, _TPB)
    ctx.synchronize()
    if in_a:
        _ = b^
        return a^
    _ = a^
    return b^


def _stratified(ctx: DeviceContext, mut rows: DeviceBuffer[DType.int32], n: Int, count: Int, replace: Bool, seed: UInt64,
                rule: Int, classes: Int) raises:
    """The rows of a stratified draw into `rows`; `rule` the address of the n int32 class codes, 0 .. classes - 1."""
    var draw = resample_key(seed, RESAMPLE_KIND_UTILS_REPLACE if replace else RESAMPLE_KIND_UTILS_PERMUTE)
    var codes = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=codes, src_ptr=i32_ptr(rule))
    var keys = ctx.enqueue_create_buffer[DType.uint64](n)
    var ranks = ctx.enqueue_create_buffer[DType.int32](1 if replace else n)
    if replace:
        ctx.enqueue_function[_class_key_kernel[False]](
            keys.unsafe_ptr(), codes.unsafe_ptr(), ranks.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
            block_dim=(_TPB, 1, 1))
    else:
        ctx.enqueue_function[_word_kernel](
            keys.unsafe_ptr(), key_lo(draw), key_hi(draw), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
        var drawn = _sorted(ctx, n, keys)
        ctx.enqueue_function[_rank_kernel](
            ranks.unsafe_ptr(), drawn.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[_class_key_kernel[True]](
            keys.unsafe_ptr(), codes.unsafe_ptr(), ranks.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
            block_dim=(_TPB, 1, 1))
        ctx.synchronize()
        _ = drawn^
    var order = _sorted(ctx, n, keys)
    var starts = ctx.enqueue_create_buffer[DType.int32](classes + 1)
    ctx.enqueue_memset(starts, Int32(n))  # (the word behind the last class; every class has a row, so each other is written)
    ctx.enqueue_function[_start_kernel](
        starts.unsafe_ptr(), order.unsafe_ptr(), codes.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
        block_dim=(_TPB, 1, 1))
    var home = transfer_download_list[DType.int32](ctx, starts, classes + 1)
    var shares = stratified_firsts(home, n, count)
    var firsts = ctx.enqueue_create_buffer[DType.int32](classes + 1)
    ctx.enqueue_copy(dst_buf=firsts, src_ptr=shares.unsafe_ptr())
    var chosen = ctx.enqueue_create_buffer[DType.int32](count)
    if replace:
        ctx.enqueue_function[_slot_kernel[True]](
            chosen.unsafe_ptr(), order.unsafe_ptr(), starts.unsafe_ptr(), firsts.unsafe_ptr(), Int32(classes), key_lo(draw),
            key_hi(draw), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
    else:
        ctx.enqueue_function[_slot_kernel[False]](
            chosen.unsafe_ptr(), order.unsafe_ptr(), starts.unsafe_ptr(), firsts.unsafe_ptr(), Int32(classes), key_lo(draw),
            key_hi(draw), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
    # the drawn rows in a random order: a stream of its own, keyed by the draw's key
    var last = resample_key(draw, RESAMPLE_KIND_UTILS_PERMUTE)
    var shuffle = ctx.enqueue_create_buffer[DType.uint64](count)
    ctx.enqueue_function[_word_kernel](
        shuffle.unsafe_ptr(), key_lo(last), key_hi(last), Int32(count), grid_dim=(_grid(count), 1, 1),
        block_dim=(_TPB, 1, 1))
    var places = _sorted(ctx, count, shuffle)
    ctx.enqueue_function[_shuffled_kernel](
        rows.unsafe_ptr(), chosen.unsafe_ptr(), places.unsafe_ptr(), Int32(count), grid_dim=(_grid(count), 1, 1),
        block_dim=(_TPB, 1, 1))
    ctx.synchronize()
    _ = len(shares)
    _ = codes^
    _ = keys^
    _ = ranks^
    _ = order^
    _ = starts^
    _ = firsts^
    _ = chosen^
    _ = shuffle^
    _ = places^


def drawn_rows_device(n: Int, count: Int, mode: Int, seed: UInt64, classes: Int, rule: Int, idx_dst: Int, srcs: List[Int],
                      dsts: List[Int], words: List[Int], slots: List[Int]) raises:
    """`resample_rows_device` for a draw by weights (`mode` DRAWN_WEIGHTED, with DRAWN_LENT of weights on the device) or by classes (DRAWN_STRATIFIED, with 1 for
    replacement): the row numbers drawn here, then its gather."""
    var replace = mode != DRAWN_STRATIFIED
    utils_validate(n, count, replace)
    var ctx = process_ctx[RESAMPLE_CTX_SLOT]()
    var rows = ctx.enqueue_create_buffer[DType.int32](count)
    if (mode & DRAWN_STRATIFIED) != 0:
        _stratified(ctx, rows, n, count, replace, seed, rule, classes)
    else:
        _weighted(ctx, rows, n, count, seed, rule, (mode & DRAWN_LENT) != 0)
    _resample_rows_gather(ctx, rows, n, count, idx_dst, srcs, dsts, words, slots)
    _ = rows^
    # DEVIATION 1946: the context dies LAST.
    _ = ctx^
