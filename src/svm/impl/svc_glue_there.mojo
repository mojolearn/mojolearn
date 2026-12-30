# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROW WORK AROUND A KERNEL SVM'S SOLVES, FROM SLOTS INTO SLOTS (lane w1090f; svm/svm_there_api.mojo SVM_GLUE_*): the
kernels of svm/impl/svc_epilogue.mojo launched on the slots of the hand-off store themselves (core/fold_x_device.mojo), so
nothing of a row's length crosses the bus. The same cells in the same order as the host-word drivers there (one body an
operation: svm/impl/svc_rows.mojo), so the words are theirs.

Each launches on the slots' OWN context (a Metal queue reads its own buffers only; core/fold_x_device.mojo
`fold_x_part_home`) and waits: the next reader copies a slot on a context of its own. The caller's device-work lock is held
(svm/svc_native_device.mojo). Serial by nature: one launch or two a call. No state."""
from max.gpu.host import DeviceBuffer

from core.device_zero import enqueue_fill
from core.fold_x_device import FOLD_X_STORE, fold_x_slot
from core.fold_x_wide import fold_x_wide_kernel
from core.hostptr import f64_ptr, i32_ptr
from svm.impl.svc_epilogue import (
    DevicePlatt, _grid, _read_status, _status, _up_i32, _up_u32, _up_u64, c_rows_kernel, fold_finish_kernel,
    fold_split_kernel, gather_kernel, perm_kernel, select_count_kernel, select_emit_kernel,
)
from svm.impl.svc_rows import FOLD_TPB, ST_OK, fold_blocks, platt_solve, shuffle_seed32


def _slot_words(word: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """The buffer of the slot the negative word names, which holds at least `words` words (a reference)."""
    if word >= 0:
        raise Error("svm: a fit in device slots was given a host address")
    var store = FOLD_X_STORE.get_or_create_ptr()
    return store[]._held(fold_x_slot(word), words)


def there_select(codes: Int, bounds: Int, index: Int, labels: Int, pair_bounds: Int, n: Int, ci: Int,
                 cj: Int) raises -> Int:
    """svc_epilogue.mojo `device_select`: the rows of class ci or cj in row order, their labels (1.0 for cj) and, with
    `bounds`, their bounds. Their count comes home."""
    var d_codes = _slot_words(codes, n)
    var d_index = _slot_words(index, n)
    var d_labels = _slot_words(labels, n)
    var ctx = d_codes.context()
    var has_c = bounds != 0
    # (one buffer is never passed twice to one launch: without bounds the kernel is given two words of its own)
    var d_c = ctx.enqueue_create_buffer[DType.float32](1)
    var d_cout = ctx.enqueue_create_buffer[DType.float32](1)
    if has_c:
        d_c = _slot_words(bounds, n)
        d_cout = _slot_words(pair_bounds, n)
    var nb = fold_blocks(n)
    var d_part = ctx.enqueue_create_buffer[DType.int32](nb)
    var d_count = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[select_count_kernel](
        d_codes.unsafe_ptr().unsafe_bitcast[Int32](), Int32(n), Int32(ci), Int32(cj), d_part.unsafe_ptr(),
        grid_dim=nb, block_dim=FOLD_TPB,
    )
    ctx.enqueue_function[select_emit_kernel](
        d_codes.unsafe_ptr().unsafe_bitcast[Int32](), Int32(n), Int32(ci), Int32(cj), d_part.unsafe_ptr(), Int32(nb),
        d_c.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(1 if has_c else 0),
        d_index.unsafe_ptr().unsafe_bitcast[Int32](), d_labels.unsafe_ptr().unsafe_bitcast[UInt32](),
        d_cout.unsafe_ptr().unsafe_bitcast[UInt32](), d_count.unsafe_ptr(),
        grid_dim=nb, block_dim=FOLD_TPB,
    )
    var count = _read_status(ctx, d_count)  # (waits)
    _ = d_codes^  # every buffer stays referenced past the wait
    _ = d_index^
    _ = d_labels^
    _ = d_c^
    _ = d_cout^
    _ = d_part^
    _ = d_count^
    return count


def there_take(src: Int, rows: Int, width: Int, index: Int, first: Int, count: Int, dst: Int, columns: Int) raises:
    """svc_epilogue.mojo `device_gather` of whole rows: dst[r] = src[index[first + r]], rows of `width` words. With
    `columns` (a slot's word; 0: none) `src` is a kernel matrix, rows x rows, and those `width` columns of the rows are
    taken in the same launch."""
    if count < 1:
        return
    var total = count * width
    var src_cols = width if columns == 0 else rows
    var d_src = _slot_words(src, rows * src_cols)
    var d_index = _slot_words(index, first + count)
    var d_dst = _slot_words(dst, total)
    var ctx = d_src.context()
    var numbers = d_index.create_sub_buffer[DType.int32](first, count)
    var d_cols = ctx.enqueue_create_buffer[DType.int32](1)
    if columns != 0:
        var held = _slot_words(columns, width)
        d_cols = held.create_sub_buffer[DType.int32](0, width)
    var st = _status(ctx)
    ctx.enqueue_function[gather_kernel](
        d_src.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(rows), Int64(src_cols), numbers.unsafe_ptr(), Int32(1),
        d_cols.unsafe_ptr(), Int32(1 if columns != 0 else 0), Int64(width), Int64(total),
        d_dst.unsafe_ptr().unsafe_bitcast[UInt32](), st.unsafe_ptr(), grid_dim=_grid(total), block_dim=FOLD_TPB,
    )
    var status = _read_status(ctx, st)  # (waits)
    _ = d_src^
    _ = numbers^
    _ = d_index^
    _ = d_dst^
    _ = d_cols^
    _ = st^
    if status != ST_OK:
        raise Error("svc gather: an index is outside the source matrix")


def there_pick(index: Int, n: Int, positions: Int, count: Int, dst: Int) raises:
    """A solved machine's support rows by X's row numbers: the `count` int32 words of the row-number slot at the host
    positions a model names, into host words (the model's own support_; no row of the data)."""
    if count < 1:
        return
    var d_index = _slot_words(index, n)
    var ctx = d_index.context()
    var d_at = _up_i32(ctx, positions, count)
    var no_cols = ctx.enqueue_create_buffer[DType.int32](1)
    var d_out = ctx.enqueue_create_buffer[DType.uint32](count)
    var st = _status(ctx)
    ctx.enqueue_function[gather_kernel](
        d_index.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(n), Int64(1), d_at.unsafe_ptr(), Int32(1),
        no_cols.unsafe_ptr(), Int32(0), Int64(1), Int64(count), d_out.unsafe_ptr(), st.unsafe_ptr(),
        grid_dim=_grid(count), block_dim=FOLD_TPB,
    )
    ctx.enqueue_copy(dst_ptr=i32_ptr(dst).unsafe_bitcast[UInt32](), src_buf=d_out)
    var status = _read_status(ctx, st)  # (waits)
    _ = d_index^
    _ = d_at^
    _ = no_cols^
    _ = d_out^
    _ = st^
    if status != ST_OK:
        raise Error("svc gather: an index is outside the source matrix")


def there_order(order: Int, decisions: Int, n: Int, key_lo: Int, key_hi: Int) raises:
    """svc_epilogue.mojo `device_splitmix_perm` into a slot, and the pair's decisions zeroed: a fold that is skipped
    leaves its own 0."""
    var d_order = _slot_words(order, n)
    var d_dec = _slot_words(decisions, n)
    var ctx = d_order.context()
    var key = shuffle_seed32((UInt64(key_hi) << 32) | UInt64(key_lo))
    ctx.enqueue_function[perm_kernel](
        d_order.unsafe_ptr().unsafe_bitcast[Int32](), Int32(n), key, grid_dim=_grid(n), block_dim=FOLD_TPB,
    )
    enqueue_fill[DType.float32](ctx, d_dec, Float32(0.0))
    ctx.synchronize()
    _ = d_order^
    _ = d_dec^


def there_fold(index: Int, order: Int, labels: Int, rows: Int, fold_labels: Int, n: Int, begin: Int,
               end: Int) raises -> Int:
    """svc_epilogue.mojo `device_fold_split`: one probability fold's training rows, then its held rows, and the training
    labels; the training rows of class i are counted, the one word that comes home."""
    if begin > end or end > n:
        raise Error("svc fold: bad fold range")
    var d_index = _slot_words(index, n)
    var d_order = _slot_words(order, n)
    var d_labels = _slot_words(labels, n)
    var d_rows = _slot_words(rows, n)
    var d_out = _slot_words(fold_labels, n)
    var ctx = d_index.context()
    var npos = _status(ctx)
    ctx.enqueue_function[fold_split_kernel](
        d_index.unsafe_ptr().unsafe_bitcast[Int32](), d_order.unsafe_ptr().unsafe_bitcast[Int32](),
        d_labels.unsafe_ptr().unsafe_bitcast[UInt32](), Int32(n), Int32(begin), Int32(end),
        d_rows.unsafe_ptr().unsafe_bitcast[Int32](), d_out.unsafe_ptr().unsafe_bitcast[UInt32](), npos.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=FOLD_TPB,
    )
    var count = _read_status(ctx, npos)  # (waits)
    _ = d_index^
    _ = d_order^
    _ = d_labels^
    _ = d_rows^
    _ = d_out^
    _ = npos^
    return count


def there_place(src: Int, decisions: Int, at: Int, count: Int) raises:
    """A fold's `count` decisions into the pair's, at the fold's place in the shuffle: one device copy."""
    if count < 1:
        return
    var d_src = _slot_words(src, count)
    var d_dec = _slot_words(decisions, at + count)
    var ctx = d_dec.context()
    ctx.enqueue_copy(dst_buf=d_dec.create_sub_buffer[DType.float32](at, count),
                     src_buf=d_src.create_sub_buffer[DType.float32](0, count))
    ctx.synchronize()
    _ = d_src^
    _ = d_dec^


def there_platt(decisions: Int, order: Int, labels: Int, consts: Int, n: Int, dst: Int) raises:
    """svc_epilogue.mojo `device_fold_finish`, then its `device_platt_train` over the same float64 words where they are:
    libsvm's (A, B) as two float64 at the host address `dst`. The Newton steps' sums come home, no row does."""
    if n < 1:
        raise Error("svc_platt_train: no decision values")
    var said = f64_ptr(dst).unsafe_bitcast[UInt64]()
    var d_dp = _slot_words(decisions, n)
    var d_order = _slot_words(order, n)
    var d_labels = _slot_words(labels, n)
    var ctx = d_dp.context()
    var d_c = _up_u32(ctx, consts, 10)
    var d_dec = ctx.enqueue_create_buffer[DType.uint64](n)
    var d_lab = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[fold_finish_kernel](
        d_dp.unsafe_ptr().unsafe_bitcast[UInt32](), d_order.unsafe_ptr().unsafe_bitcast[Int32](),
        d_labels.unsafe_ptr().unsafe_bitcast[UInt32](), d_c.unsafe_ptr(), Int32(n), d_dec.unsafe_ptr(),
        d_lab.unsafe_ptr(), grid_dim=_grid(n), block_dim=FOLD_TPB,
    )
    ctx.synchronize()  # the slots and the host constants are read by now
    _ = d_dp^
    _ = d_order^
    _ = d_labels^
    _ = d_c^
    var src = DevicePlatt(ctx, d_dec^, d_lab^, n)
    var r = platt_solve(src, n)
    said[unsafe_offset=0] = r[0]
    said[unsafe_offset=1] = r[1]
    _ = src^


def there_bounds(sample_weights: Int, codes: Int, class_weights: Int, dst: Int, n: Int, k: Int, c: UInt64) raises:
    """svc_epilogue.mojo `device_c_rows` into a slot: each row's bound C * (w_i * class_weight[y_i]) in float64, rounded
    once. The sample weights are a slot's float32 words, widened exactly there, or host float64 words (one upload)."""
    var d_dst = _slot_words(dst, n)
    var ctx = d_dst.context()
    var has_cw = class_weights != 0
    var d_sw = _up_u64(ctx, sample_weights if sample_weights > 0 else 0, n if sample_weights != 0 else 0)
    var narrow = ctx.enqueue_create_buffer[DType.float32](1)
    if sample_weights < 0:
        narrow = _slot_words(sample_weights, n)
        ctx.enqueue_function[fold_x_wide_kernel](
            narrow.unsafe_ptr(), d_sw.unsafe_ptr(), Int64(n), grid_dim=_grid(n), block_dim=FOLD_TPB,
        )
    var d_codes = ctx.enqueue_create_buffer[DType.float32](1)
    if has_cw:
        d_codes = _slot_words(codes, n)
    var d_cw = _up_u64(ctx, class_weights, k if has_cw else 0)
    var st = _status(ctx)
    ctx.enqueue_function[c_rows_kernel](
        d_sw.unsafe_ptr(), Int32(1 if sample_weights != 0 else 0), d_codes.unsafe_ptr().unsafe_bitcast[Int32](),
        d_cw.unsafe_ptr(), Int32(1 if has_cw else 0), Int32(k), c, Int32(n),
        d_dst.unsafe_ptr().unsafe_bitcast[UInt32](), st.unsafe_ptr(), grid_dim=_grid(n), block_dim=FOLD_TPB,
    )
    var status = _read_status(ctx, st)  # (waits)
    _ = d_sw^
    _ = narrow^
    _ = d_codes^
    _ = d_cw^
    _ = d_dst^
    _ = st^
    if status != ST_OK:
        raise Error("svc C rows: a class code is outside class_weight")
