# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The trees lane's element-wise glue on the device (lane cpu2-l5-trees).

`providers/python/xtrees_api_pyapi.mojo` ran these entries through the serial host loops of
`xtrees/ops.mojo` on every GPU build: gathers, the vote accumulators,
argmax, the scalings, the margin, softmax / normalize / logit,
the scatter, the RNG draws and the one-hot leaf embedding. A GPU install now runs them here: the caller's
arrays go up once, grid-wide kernels do the work, the result comes back
once. The CPU column (`-D MOJOLEARN_COLUMN_CPU`) keeps the serial loops.

BITS. Every binary64 operation is `core/soft_f64.mojo`'s integer spelling
(the Apple GPU has no float64; every float64 buffer travels as UInt64
words): `sf64_add/sub/mul/div` are correctly rounded IEEE, the host's
hardware double ops (the host's `identical_mul64` is an unfused product);
`sf64_exp/log` are `portable_exp64/log64` statement for statement, the
IEEE host's `identical_exp64/log64` under IDENTICAL. Each kernel performs
the host loop's per-element operations in the host's order (a row's class
loop stays in class order on one thread), so the words agree on every
vendor and the host column. Float compares go through `_gt64`
(IEEE: a NaN compares false, +0 == -0). The float32 product `mul_f32` is
the exact binary64 product of the widened operands rounded ONCE to binary32
(`sf64_to_f32`): the IEEE float32 product, with no FMA or flush-to-zero any
compiler could introduce. NaN results are the canonical quiet NaN (payloads
are refused by the identity contract, IDENTITY_PATHS row 39).

DATA-SIZED FOLDS. None here but `sample_indices` without
replacement, which selects by integer keys (order-free).

REFUSALS. Every index the host loop range-checked is checked by a device
kernel before anything is written; a refusal raises the host loop's message
and leaves the caller's output untouched (the host loop may have written a
prefix before it raised).
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.math import ceildiv
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.soft_f64 import (
    SF64_ONE, SF64_ZERO, sf64_add, sf64_div, sf64_exp, sf64_from_f32, sf64_from_int, sf64_is_nan, sf64_log,
    sf64_lt, sf64_mul, sf64_neg, sf64_sub, sf64_to_f32,
)
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_at, fold_x_fill_i32, fold_x_store_into  # lane w1177
from core.fold_x_word import fold_x_is_wide
from xtrees.glue_abi import ADA_CODES, ADA_DECISION, ADA_PROBA, OVO_VOTE_BY_NUMBER
from xtrees.ops import CLOCK_NEVER, WS_CHUNK, draw, stream_base
from xtrees.ops_device import (
    OPS_TPB, _blocks, _ctx, _dp, cmp_chunk_kernel, cmp_write_kernel, cnt_scan_step_kernel, weighted_cdf_on, weighted_draw_on,
)
# audit w550-a7a: the meta-estimators' per-row stages' host column (rows over the host's cores)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

#: 2^-53 as a binary64 word: `ops.unit`'s scale (exact).
comptime _TWO_M53 = UInt64(0x3CA0000000000000)
#: 2.0 as a binary64 word (`margin2`'s halving).
comptime _TWO_W = UInt64(0x4000000000000000)
#: `sample_indices`' radix select: 8-bit digits over the 53-bit keys,
#: shifts 48, 40, ..., 0.
comptime SI_DIGITS = 256
comptime SI_PASSES = 7


# ------------------------------------------------------------ helpers --


@always_inline
def _gt64(a: UInt64, b: UInt64) -> Bool:
    """IEEE `a > b` on binary64 words (a NaN compares false)."""
    if sf64_is_nan(a) or sf64_is_nan(b):
        return False
    return sf64_lt(b, a)


@always_inline
def _w(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


# A PROGRAM'S ARRAYS IN SLOTS (lane w1177: an AdaBoost whose rounds stay on the device, xtrees/trees_ada_fit_run.mojo THE
# ROUNDS IN SLOTS): an address below 0 is THE FOLD X WORD of a slot (core/fold_x_word.mojo), copied device to device where a
# host array went up, and written there where the answer came home. One compare an array for a host address, once a program.


def _up_i32(ctx: DeviceContext, p: MutPointer[Int32, MutUntrackedOrigin], n: Int) raises -> DeviceBuffer[DType.int32]:
    var d = ctx.enqueue_create_buffer[DType.int32](max(1, n))
    if n > 0:
        fold_x_fill_i32(ctx, d, Int(p), n)
    return d^


def _up_f32(ctx: DeviceContext, p: MutPointer[Float32, MutUntrackedOrigin], n: Int) raises -> DeviceBuffer[DType.float32]:
    var d = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    if n > 0:
        fold_x_fill(ctx, d, Int(p), n)
    return d^


def _up_f64(ctx: DeviceContext, p: MutPointer[Float64, MutUntrackedOrigin], n: Int) raises -> DeviceBuffer[DType.uint64]:
    """binary64 words up as UInt64 (the Apple GPU has no float64); of a slot, one of float64 words."""
    var d = ctx.enqueue_create_buffer[DType.uint64](max(1, n))
    if n > 0 and Int(p) < 0:
        if not fold_x_is_wide(Int(p)):
            raise Error("mojolearn: internal error (please report it): a float64 array of the trees' programs lies in a slot of float32 words")
        fold_x_fill_at(ctx, d.create_sub_buffer[DType.float32](0, 2 * n), Int(p), 0, 2 * n)  # (its words, as they are)
    elif n > 0:
        ctx.enqueue_copy(dst_buf=d, src_ptr=p.unsafe_bitcast[UInt64]())
    return d^


def _down_f64(ctx: DeviceContext, d: DeviceBuffer[DType.uint64], p: MutPointer[Float64, MutUntrackedOrigin], n: Int) raises:
    """The first n > 0 binary64 words of `d` where `_up_f64` read them, host words or a slot of float64 ones; waits."""
    if Int(p) < 0:
        fold_x_store_into(ctx, Int(p), d.create_sub_buffer[DType.float32](0, 2 * n), 2 * n)  # (waits)
        return
    ctx.enqueue_copy(dst_ptr=p.unsafe_bitcast[UInt64](), src_buf=d)
    ctx.synchronize()


def _flags(ctx: DeviceContext, k: Int) raises -> DeviceBuffer[DType.int32]:
    var d = ctx.enqueue_create_buffer[DType.int32](k)
    d.enqueue_fill(Int32(0))
    return d^


def _read_i32(ctx: DeviceContext, d: DeviceBuffer[DType.int32], k: Int) raises -> List[Int]:
    """The k words of `d` (exactly k long) back on the host, synchronized."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](k)
    ctx.enqueue_copy(dst_buf=h, src_buf=d)
    ctx.synchronize()
    var res = List[Int](capacity=k)
    for i in range(k):  # small-loop(k: flag words): every caller reads a few flag words
        res.append(Int(h.unsafe_ptr().unsafe_load(i)))
    _ = h^
    return res^


# ------------------------------------------------------- copies, ranges --


def row_check_kernel(
    rows: MutPointer[Int32, MutAnyOrigin], m: Int64, n: Int64, flag: MutPointer[Int32, MutAnyOrigin],
):
    """flag[0] = 1 on an index outside [0, n). Idempotent stores."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while r < Int(m):
        var i = Int(rows.unsafe_load(r))
        if i < 0 or i >= Int(n):
            flag.unsafe_store(0, Int32(1))
        r += stride


def gather_i32_kernel(
    src: MutPointer[Int32, MutAnyOrigin], rows: MutPointer[Int32, MutAnyOrigin], m: Int64,
    dst: MutPointer[Int32, MutAnyOrigin],
):
    """dst[r] = src[rows[r]], one thread per row (a copy)."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while r < Int(m):
        dst.unsafe_store(r, src.unsafe_load(Int(rows.unsafe_load(r))))
        r += stride


def gather_i32_device(
    src: MutPointer[Int32, MutUntrackedOrigin], n_src: Int,
    rows: MutPointer[Int32, MutUntrackedOrigin], n_rows: Int,
    dst: MutPointer[Int32, MutUntrackedOrigin],
) raises:
    """`ops.gather_i32` on the device: the same words, the same refusal."""
    if n_rows <= 0:
        return
    var ctx = _ctx()
    var d_src = _up_i32(ctx, src, n_src)
    var d_rows = _up_i32(ctx, rows, n_rows)
    var d_flag = _flags(ctx, 1)
    ctx.enqueue_function[row_check_kernel](
        d_rows.unsafe_ptr(), Int64(n_rows), Int64(n_src), d_flag.unsafe_ptr(),
        grid_dim=_blocks(n_rows), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 1)
    if fl[0] != 0:
        raise Error("x_trees gather: row index out of range")
    var d_dst = ctx.enqueue_create_buffer[DType.int32](n_rows)
    ctx.enqueue_function[gather_i32_kernel](
        d_src.unsafe_ptr(), d_rows.unsafe_ptr(), Int64(n_rows), d_dst.unsafe_ptr(),
        grid_dim=_blocks(n_rows), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=dst, src_buf=d_dst)
    ctx.synchronize()
    _ = d_src^
    _ = d_rows^
    _ = d_flag^
    _ = d_dst^


def put_f32_device(
    dst: MutPointer[Float32, MutUntrackedOrigin], offset: Int,
    src: MutPointer[Float32, MutUntrackedOrigin], n: Int,
) raises:
    """`ops.put_f32` on the device: src up once, down into dst[offset:]. A
    copy."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_copy(dst_buf=d, src_ptr=src)
    ctx.enqueue_copy(dst_ptr=dst.unsafe_offset(offset), src_buf=d)
    ctx.synchronize()
    _ = d^


def iota_kernel(res: MutPointer[Int32, MutAnyOrigin], n: Int64):
    """res[i] = i."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        res.unsafe_store(i, Int32(i))
        i += stride


def iota_i32_device(res: MutPointer[Int32, MutUntrackedOrigin], n: Int) raises:
    """`ops.iota_i32` on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[iota_kernel](d.unsafe_ptr(), Int64(n), grid_dim=_blocks(n), block_dim=OPS_TPB)
    ctx.enqueue_copy(dst_ptr=res, src_buf=d)
    ctx.synchronize()
    _ = d^


def fill_class_major_kernel(
    inits: MutPointer[UInt64, MutAnyOrigin], n: Int64, k: Int64, res: MutPointer[UInt64, MutAnyOrigin],
):
    """res[c * n + i] = inits[c] (a word copy), one thread per cell."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var total = Int(n) * Int(k)
    while t < total:
        res.unsafe_store(t, inits.unsafe_load(t // Int(n)))
        t += stride


def fill_class_major_f64_device(
    inits: MutPointer[Float64, MutUntrackedOrigin], n: Int, k: Int, res: MutPointer[Float64, MutUntrackedOrigin],
) raises:
    """`ops.fill_class_major_f64` on the device."""
    if n <= 0 or k <= 0:
        return
    var ctx = _ctx()
    var d_in = _up_f64(ctx, inits, k)
    var d = ctx.enqueue_create_buffer[DType.uint64](n * k)
    ctx.enqueue_function[fill_class_major_kernel](
        d_in.unsafe_ptr(), Int64(n), Int64(k), d.unsafe_ptr(), grid_dim=_blocks(n * k), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res.unsafe_bitcast[UInt64](), src_buf=d)
    ctx.synchronize()
    _ = d_in^
    _ = d^


# ------------------------------------------------------ accumulators --


def accumulate_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin], x: MutPointer[Float32, MutAnyOrigin], n: Int64, w: UInt64,
):
    """acc[i] = acc[i] + w * x[i] (two roundings, never fused)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        acc.unsafe_store(i, sf64_add(acc.unsafe_load(i), sf64_mul(w, sf64_from_f32(x.unsafe_load(i)))))
        i += stride


def accumulate_device(
    acc: MutPointer[Float64, MutUntrackedOrigin], x: MutPointer[Float32, MutUntrackedOrigin], n: Int, weight: Float64,
) raises:
    """`ops.accumulate` on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_acc = _up_f64(ctx, acc, n)
    var d_x = _up_f32(ctx, x, n)
    ctx.enqueue_function[accumulate_kernel](
        _dp(d_acc), _dp(d_x), Int64(n), _w(weight), grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=acc.unsafe_bitcast[UInt64](), src_buf=d_acc)
    ctx.synchronize()
    _ = d_acc^
    _ = d_x^


def accumulate_cols_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin], x: MutPointer[Float32, MutAnyOrigin], cols: MutPointer[Int32, MutAnyOrigin],
    n: Int64, k: Int64, ks: Int64, w: UInt64,
):
    """One thread per row walks its ks columns in order (`cols` may repeat
    a column: the in-order adds are the host's)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        for c in range(Int(ks)):
            var j = i * Int(k) + Int(cols.unsafe_load(c))
            acc.unsafe_store(j, sf64_add(acc.unsafe_load(j), sf64_mul(w, sf64_from_f32(x.unsafe_load(i * Int(ks) + c)))))
        i += stride


def accumulate_cols_device(
    acc: MutPointer[Float64, MutUntrackedOrigin], x: MutPointer[Float32, MutUntrackedOrigin],
    cols: MutPointer[Int32, MutUntrackedOrigin], n: Int, k: Int, ks: Int, weight: Float64,
) raises:
    """`ops.accumulate_cols` on the device: the column check first (the
    host's refusal), then one thread per row."""
    var ctx = _ctx()
    var d_cols = _up_i32(ctx, cols, ks)
    if ks > 0:
        var d_flag = _flags(ctx, 1)
        ctx.enqueue_function[row_check_kernel](
            _dp(d_cols), Int64(ks), Int64(k), _dp(d_flag), grid_dim=_blocks(ks), block_dim=OPS_TPB,
        )
        var fl = _read_i32(ctx, d_flag, 1)
        _ = d_flag^
        if fl[0] != 0:
            raise Error("x_trees accumulate_cols: column out of range")
    if n <= 0 or ks <= 0:
        _ = d_cols^
        return
    var d_acc = _up_f64(ctx, acc, n * k)
    var d_x = _up_f32(ctx, x, n * ks)
    ctx.enqueue_function[accumulate_cols_kernel](
        _dp(d_acc), _dp(d_x), _dp(d_cols), Int64(n), Int64(k), Int64(ks), _w(weight),
        grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=acc.unsafe_bitcast[UInt64](), src_buf=d_acc)
    ctx.synchronize()
    _ = d_cols^
    _ = d_acc^
    _ = d_x^


def accumulate_cols_many_device(
    acc: MutPointer[Float64, MutUntrackedOrigin], xs: List[Int], cols: List[Int], widths: List[Int],
    weights: List[Float64], n: Int, k: Int,
) raises:
    """`accumulate_cols_device` for several members in one call (lane
    ne2-b-members, N083): acc goes up once and comes back once; for each
    member in order its columns go up and are checked (the host's refusal),
    its block goes up and `accumulate_cols_kernel` adds it into the resident
    acc. The same kernel over the same words in the same order as one call
    per member: the same bits. Each member's buffers are released only after
    the stream has finished with them (one synchronize per member)."""
    var ctx = _ctx()
    var m = len(xs)
    var d_acc = _up_f64(ctx, acc, n * k if n > 0 else 0)
    for j in range(m):
        var ks = widths[j]
        var d_c = _up_i32(ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols[j]), ks)
        if ks > 0:
            var d_flag = _flags(ctx, 1)
            ctx.enqueue_function[row_check_kernel](
                _dp(d_c), Int64(ks), Int64(k), _dp(d_flag), grid_dim=_blocks(ks), block_dim=OPS_TPB,
            )
            var fl = _read_i32(ctx, d_flag, 1)
            _ = d_flag^
            if fl[0] != 0:
                raise Error("x_trees accumulate_cols: column out of range")
        if n > 0 and ks > 0:
            var d_x = _up_f32(ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=xs[j]), n * ks)
            ctx.enqueue_function[accumulate_cols_kernel](
                _dp(d_acc), _dp(d_x), _dp(d_c), Int64(n), Int64(k), Int64(ks), _w(weights[j]),
                grid_dim=_blocks(n), block_dim=OPS_TPB,
            )
            ctx.synchronize()
            _ = d_x^
        _ = d_c^
    if n > 0:
        ctx.enqueue_copy(dst_ptr=acc.unsafe_bitcast[UInt64](), src_buf=d_acc)
        ctx.synchronize()
    _ = d_acc^


def rows_mark_kernel(
    rows: MutPointer[Int32, MutAnyOrigin], m: Int64, n: Int64, cnt: MutPointer[Int32, MutAnyOrigin],
    flag: MutPointer[Int32, MutAnyOrigin],
):
    """flag[0] = 1 on a row outside [0, n); cnt[row] counts its draws by
    integer atomics, flag[1] = 1 when a row is met twice."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while r < Int(m):
        var i = Int(rows.unsafe_load(r))
        if i < 0 or i >= Int(n):
            flag.unsafe_store(0, Int32(1))
        else:
            var old = Atomic.fetch_add(cnt.unsafe_offset(i), Int32(1))
            if old >= Int32(1):
                flag.unsafe_store(1, Int32(1))
        r += stride


def accumulate_rows_cells_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin], k: Int64, x: MutPointer[UInt64, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin], m: Int64,
):
    """Distinct rows: one thread per (r, c), acc[rows[r], c] += x[r, c]."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var total = Int(m) * Int(k)
    while t < total:
        var r = t // Int(k)
        var c = t - r * Int(k)
        var j = Int(rows.unsafe_load(r)) * Int(k) + c
        acc.unsafe_store(j, sf64_add(acc.unsafe_load(j), x.unsafe_load(t)))
        t += stride


def accumulate_rows_cols_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin], k: Int64, x: MutPointer[UInt64, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin], m: Int64,
):
    """Repeated rows: one thread per column c walks r in order, so a cell
    met twice takes its adds in the host's order."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while c < Int(k):
        for r in range(Int(m)):
            var j = Int(rows.unsafe_load(r)) * Int(k) + c
            acc.unsafe_store(j, sf64_add(acc.unsafe_load(j), x.unsafe_load(r * Int(k) + c)))
        c += stride


def accumulate_rows_device(
    acc: MutPointer[Float64, MutUntrackedOrigin], n: Int, k: Int, x: MutPointer[Float64, MutUntrackedOrigin],
    rows: MutPointer[Int32, MutUntrackedOrigin], m: Int,
) raises:
    """`ops.accumulate_rows` on the device. A mark kernel range-checks the
    rows (the host's refusal) and counts each row's draws with integer
    atomics. Distinct rows (the out-of-bag case): one thread per (r, c).
    A repeated row: one thread per column walking r in order, the host's
    add order for every cell (parallel over the k columns only)."""
    if m <= 0:
        return
    var ctx = _ctx()
    var d_rows = _up_i32(ctx, rows, m)
    var d_cnt = ctx.enqueue_create_buffer[DType.int32](max(1, n))
    d_cnt.enqueue_fill(Int32(0))
    var d_flag = _flags(ctx, 2)
    ctx.enqueue_function[rows_mark_kernel](
        d_rows.unsafe_ptr(), Int64(m), Int64(n), d_cnt.unsafe_ptr(), d_flag.unsafe_ptr(),
        grid_dim=_blocks(m), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 2)
    if fl[0] != 0:
        raise Error("x_trees accumulate_rows: row out of range")
    if k <= 0:
        return
    var d_acc = _up_f64(ctx, acc, n * k)
    var d_x = _up_f64(ctx, x, m * k)
    if fl[1] == 0:
        ctx.enqueue_function[accumulate_rows_cells_kernel](
            d_acc.unsafe_ptr(), Int64(k), d_x.unsafe_ptr(), d_rows.unsafe_ptr(), Int64(m),
            grid_dim=_blocks(m * k), block_dim=OPS_TPB,
        )
    else:
        ctx.enqueue_function[accumulate_rows_cols_kernel](
            d_acc.unsafe_ptr(), Int64(k), d_x.unsafe_ptr(), d_rows.unsafe_ptr(), Int64(m),
            grid_dim=_blocks(k), block_dim=OPS_TPB,
        )
    ctx.enqueue_copy(dst_ptr=acc.unsafe_bitcast[UInt64](), src_buf=d_acc)
    ctx.synchronize()
    _ = d_rows^
    _ = d_cnt^
    _ = d_flag^
    _ = d_acc^
    _ = d_x^


def accumulate_onehot_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin], codes: MutPointer[Int32, MutAnyOrigin], n: Int64, k: Int64,
    on: UInt64, off: UInt64,
):
    """acc[i, c] += on if codes[i] == c else off, one thread per cell."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var total = Int(n) * Int(k)
    while t < total:
        var i = t // Int(k)
        var c = t - i * Int(k)
        var v = on if c == Int(codes.unsafe_load(i)) else off
        acc.unsafe_store(t, sf64_add(acc.unsafe_load(t), v))
        t += stride


def accumulate_onehot_device(
    acc: MutPointer[Float64, MutUntrackedOrigin], codes: MutPointer[Int32, MutUntrackedOrigin],
    n: Int, k: Int, on: Float64, off: Float64,
) raises:
    """`ops.accumulate_onehot` on the device: the code check, then one
    thread per cell."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_codes = _up_i32(ctx, codes, n)
    var d_flag = _flags(ctx, 1)
    ctx.enqueue_function[row_check_kernel](
        _dp(d_codes), Int64(n), Int64(k), _dp(d_flag), grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 1)
    if fl[0] != 0:
        raise Error("x_trees accumulate_onehot: code out of range")
    var d_acc = _up_f64(ctx, acc, n * k)
    ctx.enqueue_function[accumulate_onehot_kernel](
        _dp(d_acc), _dp(d_codes), Int64(n), Int64(k), _w(on), _w(off),
        grid_dim=_blocks(n * k), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=acc.unsafe_bitcast[UInt64](), src_buf=d_acc)
    ctx.synchronize()
    _ = d_codes^
    _ = d_flag^
    _ = d_acc^


# ------------------------------------------------------------ argmax --


def argmax_rows_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64, k: Int64, res: MutPointer[Int32, MutAnyOrigin]):
    """First maximum of each row (strict >: a tie keeps the lower index)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        var best = 0
        for c in range(1, Int(k)):
            if _gt64(x.unsafe_load(i * Int(k) + c), x.unsafe_load(i * Int(k) + best)):
                best = c
        res.unsafe_store(i, Int32(best))
        i += stride


def argmax_rows_device(
    x: MutPointer[Float64, MutUntrackedOrigin], n: Int, k: Int, res: MutPointer[Int32, MutUntrackedOrigin],
) raises:
    """`ops.argmax_rows` on the device, one thread per row."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, n * k)
    var d_res = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[argmax_rows_kernel](
        _dp(d_x), Int64(n), Int64(k), _dp(d_res), grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res, src_buf=d_res)
    ctx.synchronize()
    _ = d_x^
    _ = d_res^


# ------------------------------------------------- binary64 elementwise --


def scale_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64, divisor: UInt64):
    """x[i] = x[i] / divisor."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        x.unsafe_store(i, sf64_div(x.unsafe_load(i), divisor))
        i += stride


def scale_f64_device(x: MutPointer[Float64, MutUntrackedOrigin], n: Int, divisor: Float64) raises:
    """`ops.scale_f64` on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, n)
    ctx.enqueue_function[scale_kernel](_dp(d_x), Int64(n), _w(divisor), grid_dim=_blocks(n), block_dim=OPS_TPB)
    ctx.enqueue_copy(dst_ptr=x.unsafe_bitcast[UInt64](), src_buf=d_x)
    ctx.synchronize()
    _ = d_x^


#: xtrees/glue_abi.mojo BOOST_LEAST as a binary64 word.
comptime _BOOST_LEAST = UInt64(0x3CB0000000000000)


def boost_scale_kernel(w: MutPointer[UInt64, MutAnyOrigin], n: Int64, total: UInt64):
    """`ops.boost_scale`, one thread per row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        var own = w.unsafe_load(i)
        var part = sf64_div(own, total)
        w.unsafe_store(i, _BOOST_LEAST if _gt64(own, SF64_ZERO) and _gt64(_BOOST_LEAST, part) else part)
        i += stride


def boost_scale_device(w: MutPointer[Float64, MutUntrackedOrigin], n: Int, total: Float64) raises:
    """`ops.boost_scale` on the device."""
    var ctx = _ctx()
    var d_w = _up_f64(ctx, w, n)
    ctx.enqueue_function[boost_scale_kernel](_dp(d_w), Int64(n), _w(total), grid_dim=_blocks(n), block_dim=OPS_TPB)
    _down_f64(ctx, d_w, w, n)  # (waits)
    _ = d_w^


def scale_to_f32_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64, factor: UInt64, res: MutPointer[Float32, MutAnyOrigin]):
    """res[i] = float32(x[i] * factor): one binary64 product, one narrowing."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        res.unsafe_store(i, sf64_to_f32(sf64_mul(x.unsafe_load(i), factor)))
        i += stride


def scale_to_f32_device(
    x: MutPointer[Float64, MutUntrackedOrigin], n: Int, factor: Float64, res: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """`ops.scale_to_f32` on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, n)
    var d_res = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[scale_to_f32_kernel](
        _dp(d_x), Int64(n), _w(factor), _dp(d_res), grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    fold_x_emit(ctx, d_res, Int(res), n)  # (waits)
    _ = d_x^
    _ = d_res^


def margin2_kernel(
    acc: MutPointer[UInt64, MutAnyOrigin], n: Int64, mode: Int64,
    out_f: MutPointer[UInt64, MutAnyOrigin], out_i: MutPointer[Int32, MutAnyOrigin],
):
    """`ops.margin2`'s three bodies, one thread per row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        var d = sf64_sub(acc.unsafe_load(2 * i + 1), acc.unsafe_load(2 * i))
        if mode == 0:
            out_f.unsafe_store(i, d)
        elif mode == 1:
            out_i.unsafe_store(i, Int32(1) if _gt64(d, SF64_ZERO) else Int32(0))
        else:
            var h = sf64_div(d, _TWO_W)
            out_f.unsafe_store(2 * i, sf64_neg(h))
            out_f.unsafe_store(2 * i + 1, h)
        i += stride


def margin2_device(
    acc: MutPointer[Float64, MutUntrackedOrigin], n: Int, mode: Int,
    dst_f: MutPointer[Float64, MutUntrackedOrigin], dst_i: MutPointer[Int32, MutUntrackedOrigin],
) raises:
    """`ops.margin2` on the device: the same mode refusal, the same words."""
    if mode < 0 or mode > 2:
        raise Error("x_trees_margin2: mode must be 0, 1 or 2")
    if n <= 0:
        return
    var ctx = _ctx()
    var d_acc = _up_f64(ctx, acc, 2 * n)
    var d_f = ctx.enqueue_create_buffer[DType.uint64](2 * n if mode == 2 else (n if mode == 0 else 1))
    var d_i = ctx.enqueue_create_buffer[DType.int32](n if mode == 1 else 1)
    ctx.enqueue_function[margin2_kernel](
        _dp(d_acc), Int64(n), Int64(mode), _dp(d_f), _dp(d_i),
        grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    if mode == 1:
        ctx.enqueue_copy(dst_ptr=dst_i, src_buf=d_i)
    else:
        ctx.enqueue_copy(dst_ptr=dst_f.unsafe_bitcast[UInt64](), src_buf=d_f)
    ctx.synchronize()
    _ = d_acc^
    _ = d_f^
    _ = d_i^


def softmax_rows_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64, k: Int64):
    """`ops.softmax_rows`' row body, one thread per row: the max by `>` in
    class order, exp(x - max) in class order, the sum in class order, the
    divisions."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var kk = Int(k)
    while i < Int(n):
        var m = x.unsafe_load(i * kk)
        for c in range(1, kk):
            var v = x.unsafe_load(i * kk + c)
            if _gt64(v, m):
                m = v
        var s = SF64_ZERO
        for c in range(kk):
            var e = sf64_exp(sf64_sub(x.unsafe_load(i * kk + c), m))
            x.unsafe_store(i * kk + c, e)
            s = sf64_add(s, e)
        for c in range(kk):
            x.unsafe_store(i * kk + c, sf64_div(x.unsafe_load(i * kk + c), s))
        i += stride


def softmax_rows_device(x: MutPointer[Float64, MutUntrackedOrigin], n: Int, k: Int) raises:
    """`ops.softmax_rows` on the device."""
    if n <= 0 or k <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, n * k)
    ctx.enqueue_function[softmax_rows_kernel](_dp(d_x), Int64(n), Int64(k), grid_dim=_blocks(n), block_dim=OPS_TPB)
    ctx.enqueue_copy(dst_ptr=x.unsafe_bitcast[UInt64](), src_buf=d_x)
    ctx.synchronize()
    _ = d_x^


def ada_vote_device(answer: Int, codes: List[Int], weights: List[Float64], n: Int, k: Int, finish: Int, total: Float64) raises:
    """XT_ADA_VOTE (xtrees/glue_abi.mojo): every round's one-hot vote of its codes, +a for its class and -a / (k - 1) for each
    other, added in the rounds' order on the device, over the weights' sum `total`, then the finish: the same kernels in the
    same order as one glue call each, behind one wait. Codes and answer are host words, or a hand-off slot's."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_acc = ctx.enqueue_create_buffer[DType.uint64](n * k)
    d_acc.enqueue_fill(SF64_ZERO)
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    var d_flag = _flags(ctx, 1)
    for i in range(len(codes)):  # driver-loop: over the rounds
        fold_x_fill_i32(ctx, d_codes, codes[i], n)
        ctx.enqueue_function[row_check_kernel](
            _dp(d_codes), Int64(n), Int64(k), _dp(d_flag), grid_dim=_blocks(n), block_dim=OPS_TPB,
        )
        ctx.enqueue_function[accumulate_onehot_kernel](
            _dp(d_acc), _dp(d_codes), Int64(n), Int64(k), _w(weights[i]), _w(-weights[i] / Float64(k - 1)),
            grid_dim=_blocks(n * k), block_dim=OPS_TPB,
        )
    ctx.enqueue_function[scale_kernel](_dp(d_acc), Int64(n * k), _w(total), grid_dim=_blocks(n * k), block_dim=OPS_TPB)
    var pairs = k == 2 and finish != ADA_CODES  # (two classes: the margin, or its two halves, in words of its own)
    var d_two = ctx.enqueue_create_buffer[DType.uint64](2 * n if pairs else 1)
    var d_class = ctx.enqueue_create_buffer[DType.int32](n if finish == ADA_CODES else 1)
    if k == 2:
        ctx.enqueue_function[margin2_kernel](
            _dp(d_acc), Int64(n), Int64(0 if finish == ADA_DECISION else (2 if finish == ADA_PROBA else 1)), _dp(d_two),
            _dp(d_class), grid_dim=_blocks(n), block_dim=OPS_TPB,
        )
    elif finish == ADA_CODES:
        ctx.enqueue_function[argmax_rows_kernel](
            _dp(d_acc), Int64(n), Int64(k), _dp(d_class), grid_dim=_blocks(n), block_dim=OPS_TPB,
        )
    elif finish == ADA_PROBA:
        ctx.enqueue_function[scale_kernel](
            _dp(d_acc), Int64(n * k), _w(Float64(k - 1)), grid_dim=_blocks(n * k), block_dim=OPS_TPB,
        )
    if finish == ADA_PROBA:
        ctx.enqueue_function[softmax_rows_kernel](
            _dp(d_two) if pairs else _dp(d_acc), Int64(n), Int64(k), grid_dim=_blocks(n), block_dim=OPS_TPB,
        )
    if _read_i32(ctx, d_flag, 1)[0] != 0:  # (waits for everything above)
        raise Error("x_trees ada_vote: code out of range")
    if finish == ADA_CODES:
        fold_x_emit(ctx, d_class, answer, n)  # (waits)
    else:
        var count = n if finish == ADA_DECISION and k == 2 else n * k
        var d_out = d_two.create_sub_buffer[DType.uint64](0, count) if pairs else d_acc.create_sub_buffer[DType.uint64](0, count)
        _down_f64(ctx, d_out, MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=answer), count)  # (waits)
    _ = d_acc^
    _ = d_codes^
    _ = d_flag^
    _ = d_two^
    _ = d_class^


def normalize_rows_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64, k: Int64, uni: UInt64):
    """`ops.normalize_rows`' row body: the sum in class order, x / sum when
    the sum is > 0, else the uniform 1 / k (DEVIATION 5605)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var kk = Int(k)
    while i < Int(n):
        var s = SF64_ZERO
        for c in range(kk):
            s = sf64_add(s, x.unsafe_load(i * kk + c))
        var pos = _gt64(s, SF64_ZERO)
        for c in range(kk):
            if pos:
                x.unsafe_store(i * kk + c, sf64_div(x.unsafe_load(i * kk + c), s))
            else:
                x.unsafe_store(i * kk + c, uni)
        i += stride


def normalize_rows_device(x: MutPointer[Float64, MutUntrackedOrigin], n: Int, k: Int) raises:
    """`ops.normalize_rows` on the device, one thread per row."""
    if n <= 0 or k <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, n * k)
    ctx.enqueue_function[normalize_rows_kernel](
        _dp(d_x), Int64(n), Int64(k), sf64_div(SF64_ONE, sf64_from_int(k)),
        grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=x.unsafe_bitcast[UInt64](), src_buf=d_x)
    ctx.synchronize()
    _ = d_x^


def logit_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64):
    """x = log(x / (1 - x)): one subtraction, one division, the pinned log."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        var v = x.unsafe_load(i)
        x.unsafe_store(i, sf64_log(sf64_div(v, sf64_sub(SF64_ONE, v))))
        i += stride


def logit_device(x: MutPointer[Float64, MutUntrackedOrigin], n: Int) raises:
    """`ops.logit` on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, n)
    ctx.enqueue_function[logit_kernel](_dp(d_x), Int64(n), grid_dim=_blocks(n), block_dim=OPS_TPB)
    ctx.enqueue_copy(dst_ptr=x.unsafe_bitcast[UInt64](), src_buf=d_x)
    ctx.synchronize()
    _ = d_x^


def complement_pairs_kernel(x: MutPointer[UInt64, MutAnyOrigin], n: Int64):
    """x[2 i] = 1 - x[2 i + 1]."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        x.unsafe_store(2 * i, sf64_sub(SF64_ONE, x.unsafe_load(2 * i + 1)))
        i += stride


def complement_pairs_device(x: MutPointer[Float64, MutUntrackedOrigin], n: Int) raises:
    """`ops.complement_pairs` on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_x = _up_f64(ctx, x, 2 * n)
    ctx.enqueue_function[complement_pairs_kernel](_dp(d_x), Int64(n), grid_dim=_blocks(n), block_dim=OPS_TPB)
    ctx.enqueue_copy(dst_ptr=x.unsafe_bitcast[UInt64](), src_buf=d_x)
    ctx.synchronize()
    _ = d_x^


def uniform_kernel(res: MutPointer[UInt64, MutAnyOrigin], n: Int64, base: UInt64):
    """res[k] = unit(draw(base, k)): the top 53 bits times 2^-53 (exact)."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while k < Int(n):
        res.unsafe_store(k, sf64_mul(sf64_from_int(Int(draw(base, k) >> 11)), _TWO_M53))
        k += stride


def uniform_device(res: MutPointer[Float64, MutUntrackedOrigin], n: Int, seed: Int, stream: Int) raises:
    """`ops.uniform` on the device: the draws are made on the device."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[uniform_kernel](d.unsafe_ptr(), Int64(n), stream_base(seed, stream), grid_dim=_blocks(n), block_dim=OPS_TPB)
    ctx.enqueue_copy(dst_ptr=res.unsafe_bitcast[UInt64](), src_buf=d)
    ctx.synchronize()
    _ = d^


# TOMBSTONE (lane untangle-loads-2, 2026-12-02): `mul_f32_kernel` and `mul_f32_device` moved unchanged to core/label_weights_kernels.mojo
# (family-neutral: the linear family's class-weight programs use them too). Code recoverable at 55f7b25ed1.


# --------------------------------------------------- scatter, leaves --


def scatter_own_kernel(
    rows: MutPointer[Int32, MutAnyOrigin], m: Int64, n_dst: Int64, owner: MutPointer[Int32, MutAnyOrigin],
    flag: MutPointer[Int32, MutAnyOrigin],
):
    """flag[0] = 1 on a row outside [0, n_dst); owner[row] = the LAST r
    that writes it (integer atomic max): the host loop's last write wins."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while r < Int(m):
        var i = Int(rows.unsafe_load(r))
        if i < 0 or i >= Int(n_dst):
            flag.unsafe_store(0, Int32(1))
        else:
            _ = Atomic.max(owner.unsafe_offset(i), Int32(r))
        r += stride


def scatter_kernel(
    dst: MutPointer[UInt64, MutAnyOrigin], n_cols: Int64, src: MutPointer[Float32, MutAnyOrigin], m: Int64, c: Int64,
    rows: MutPointer[Int32, MutAnyOrigin], col0: Int64, owner: MutPointer[Int32, MutAnyOrigin],
):
    """dst[rows[r], col0 + j] = float64(src[r, j]) for the owning r, one
    thread per (r, j). A widening copy."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var total = Int(m) * Int(c)
    while t < total:
        var r = t // Int(c)
        var j = t - r * Int(c)
        var i = Int(rows.unsafe_load(r))
        if Int(owner.unsafe_load(i)) == r:
            dst.unsafe_store(i * Int(n_cols) + Int(col0) + j, sf64_from_f32(src.unsafe_load(t)))
        t += stride


def scatter_device(
    dst: MutPointer[Float64, MutUntrackedOrigin], n_dst: Int, n_cols: Int,
    src: MutPointer[Float32, MutUntrackedOrigin], m: Int, c: Int,
    rows: MutPointer[Int32, MutUntrackedOrigin], col0: Int,
) raises:
    """The `x_trees_scatter` binding on the device: its row refusal by a
    check kernel, then `ops.scatter`'s cells. A repeated row takes the last
    r's values (the host loop's last write) through the owner pass. The
    binding has already refused col0 + c > n_cols."""
    if m <= 0:
        return
    var ctx = _ctx()
    var d_rows = _up_i32(ctx, rows, m)
    var d_own = ctx.enqueue_create_buffer[DType.int32](max(1, n_dst))
    d_own.enqueue_fill(Int32(-1))
    var d_flag = _flags(ctx, 1)
    ctx.enqueue_function[scatter_own_kernel](
        d_rows.unsafe_ptr(), Int64(m), Int64(n_dst), d_own.unsafe_ptr(), d_flag.unsafe_ptr(),
        grid_dim=_blocks(m), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 1)
    if fl[0] != 0:
        raise Error("x_trees_scatter: row out of range")
    if c <= 0:
        return
    var d_dst = _up_f64(ctx, dst, n_dst * n_cols)
    var d_src = _up_f32(ctx, src, m * c)
    ctx.enqueue_function[scatter_kernel](
        d_dst.unsafe_ptr(), Int64(n_cols), d_src.unsafe_ptr(), Int64(m), Int64(c), d_rows.unsafe_ptr(), Int64(col0),
        d_own.unsafe_ptr(), grid_dim=_blocks(m * c), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=dst.unsafe_bitcast[UInt64](), src_buf=d_dst)
    ctx.synchronize()
    _ = d_rows^
    _ = d_own^
    _ = d_flag^
    _ = d_dst^
    _ = d_src^


def max_index_kernel(
    idx: MutPointer[Int32, MutAnyOrigin], n: Int64, base: MutPointer[Int32, MutAnyOrigin], nb: Int64,
    flag: MutPointer[Int32, MutAnyOrigin], mx: MutPointer[Int32, MutAnyOrigin],
):
    """For every cell t: j = idx[t] (+ base[t % nb] when nb > 0); flag[0] = 1
    on a negative j, mx[0] = max j (integer atomic). Sizes the table the
    host loop indexes without a length."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while t < Int(n):
        var j = Int(idx.unsafe_load(t))
        if nb > 0:
            j += Int(base.unsafe_load(t % Int(nb)))
        if j < 0:
            flag.unsafe_store(0, Int32(1))
        else:
            _ = Atomic.max(mx, Int32(j))
        t += stride


def _table_len(
    ctx: DeviceContext, d_idx: DeviceBuffer[DType.int32], n: Int, d_base: DeviceBuffer[DType.int32], nb: Int,
) raises -> Int:
    """1 + the largest table index the cells reach, or -1 when one is
    negative."""
    var d_flag = _flags(ctx, 1)
    var d_mx = ctx.enqueue_create_buffer[DType.int32](1)
    d_mx.enqueue_fill(Int32(0))
    ctx.enqueue_function[max_index_kernel](
        rebind[MutPointer[Int32, MutAnyOrigin]](d_idx.unsafe_ptr()), Int64(n),
        rebind[MutPointer[Int32, MutAnyOrigin]](d_base.unsafe_ptr()), Int64(nb),
        rebind[MutPointer[Int32, MutAnyOrigin]](d_flag.unsafe_ptr()),
        rebind[MutPointer[Int32, MutAnyOrigin]](d_mx.unsafe_ptr()),
        grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 1)
    var mx = _read_i32(ctx, d_mx, 1)
    _ = d_flag^
    _ = d_mx^
    if fl[0] != 0:
        return -1
    return mx[0] + 1


def onehot_leaves_kernel(
    nodes: MutPointer[Int32, MutAnyOrigin], base: MutPointer[Int32, MutAnyOrigin], node_col: MutPointer[Int32, MutAnyOrigin],
    n: Int64, nt: Int64, n_cols: Int64, res: MutPointer[UInt64, MutAnyOrigin], flag: MutPointer[Int32, MutAnyOrigin],
):
    """res[i, node_col[base[t] + nodes[i, t]]] = 1.0, one thread per (i, t);
    flag[0] = 1 on a column outside [0, n_cols). Idempotent stores."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var total = Int(n) * Int(nt)
    while t < total:
        var i = t // Int(nt)
        var tr = t - i * Int(nt)
        var c = Int(node_col.unsafe_load(Int(base.unsafe_load(tr)) + Int(nodes.unsafe_load(t))))
        if c < 0 or c >= Int(n_cols):
            flag.unsafe_store(0, Int32(1))
        else:
            res.unsafe_store(i * Int(n_cols) + c, SF64_ONE)
        t += stride


def onehot_leaves_device(
    nodes: MutPointer[Int32, MutUntrackedOrigin], tree_base: MutPointer[Int32, MutUntrackedOrigin],
    node_col: MutPointer[Int32, MutUntrackedOrigin], n: Int, n_trees: Int, n_cols: Int,
    res: MutPointer[Float64, MutUntrackedOrigin],
) raises:
    """`ops.onehot_leaves` on the device. `node_col` comes without a length:
    a max-index pass sizes the prefix the cells reach (the host loop reads
    exactly those entries); a negative index, which the host loop would
    read out of bounds, is refused with the leaf-column message. `res` goes
    up and back so cells the embedding does not set keep the caller's words."""
    if n <= 0 or n_trees <= 0:
        return
    var ctx = _ctx()
    var d_nodes = _up_i32(ctx, nodes, n * n_trees)
    var d_base = _up_i32(ctx, tree_base, n_trees)
    var tl = _table_len(ctx, d_nodes, n * n_trees, d_base, n_trees)
    if tl < 0:
        raise Error("x_trees onehot_leaves: a row reached a node that is not a leaf column")
    var d_col = _up_i32(ctx, node_col, tl)
    var d_res = _up_f64(ctx, res, n * n_cols)
    var d_flag = _flags(ctx, 1)
    ctx.enqueue_function[onehot_leaves_kernel](
        d_nodes.unsafe_ptr(), d_base.unsafe_ptr(), d_col.unsafe_ptr(), Int64(n), Int64(n_trees), Int64(n_cols),
        d_res.unsafe_ptr(), d_flag.unsafe_ptr(), grid_dim=_blocks(n * n_trees), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 1)
    if fl[0] != 0:
        raise Error("x_trees onehot_leaves: a row reached a node that is not a leaf column")
    if n_cols > 0:
        ctx.enqueue_copy(dst_ptr=res.unsafe_bitcast[UInt64](), src_buf=d_res)
        ctx.synchronize()
    _ = d_nodes^
    _ = d_base^
    _ = d_col^
    _ = d_res^
    _ = d_flag^


def onehot_leaves_csr_kernel(
    nodes: MutPointer[Int32, MutAnyOrigin], base: MutPointer[Int32, MutAnyOrigin], node_col: MutPointer[Int32, MutAnyOrigin],
    n: Int64, nt: Int64, n_cols: Int64, indices: MutPointer[Int32, MutAnyOrigin], indptr: MutPointer[Int32, MutAnyOrigin],
    data: MutPointer[Float32, MutAnyOrigin], flag: MutPointer[Int32, MutAnyOrigin],
):
    """The one-hot leaf embedding as CSR (lane w520-s4a, RandomTreesEmbedding(sparse_output=True)): one thread per
    (i, t) writes entry i * nt + t, its column node_col[base[t] + nodes[i, t]] (increasing in t: tree t's columns
    follow tree t - 1's) and its value 1.0; the (i, 0) thread writes indptr[i] = i * nt, thread 0 also
    indptr[n] = n * nt (the fixed stride: every row has one entry per tree). flag[0] = 1 on a column outside
    [0, n_cols)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var total = Int(n) * Int(nt)
    if t == 0:
        indptr.unsafe_store(Int(n), Int32(total))
    while t < total:
        var i = t // Int(nt)
        var tr = t - i * Int(nt)
        var c = Int(node_col.unsafe_load(Int(base.unsafe_load(tr)) + Int(nodes.unsafe_load(t))))
        if c < 0 or c >= Int(n_cols):
            flag.unsafe_store(0, Int32(1))
        indices.unsafe_store(t, Int32(c))
        data.unsafe_store(t, Float32(1.0))
        if tr == 0:
            indptr.unsafe_store(i, Int32(t))
        t += stride


def onehot_leaves_csr_device(
    nodes: MutPointer[Int32, MutUntrackedOrigin], tree_base: MutPointer[Int32, MutUntrackedOrigin],
    node_col: MutPointer[Int32, MutUntrackedOrigin], n: Int, n_trees: Int, n_cols: Int,
    indices: MutPointer[Int32, MutUntrackedOrigin], indptr: MutPointer[Int32, MutUntrackedOrigin],
    data: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """`ops.onehot_leaves_csr` on the device (`onehot_leaves_device`'s sizing and refusal); the three CSR arrays come
    down once each."""
    if n <= 0 or n_trees <= 0:
        return
    var ctx = _ctx()
    var d_nodes = _up_i32(ctx, nodes, n * n_trees)
    var d_base = _up_i32(ctx, tree_base, n_trees)
    var tl = _table_len(ctx, d_nodes, n * n_trees, d_base, n_trees)
    if tl < 0:
        raise Error("x_trees onehot_leaves: a row reached a node that is not a leaf column")
    var d_col = _up_i32(ctx, node_col, tl)
    var d_ind = ctx.enqueue_create_buffer[DType.int32](n * n_trees)
    var d_ptr = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var d_val = ctx.enqueue_create_buffer[DType.float32](n * n_trees)
    var d_flag = _flags(ctx, 1)
    ctx.enqueue_function[onehot_leaves_csr_kernel](
        d_nodes.unsafe_ptr(), d_base.unsafe_ptr(), d_col.unsafe_ptr(), Int64(n), Int64(n_trees), Int64(n_cols),
        d_ind.unsafe_ptr(), d_ptr.unsafe_ptr(), d_val.unsafe_ptr(), d_flag.unsafe_ptr(),
        grid_dim=_blocks(n * n_trees), block_dim=OPS_TPB,
    )
    var fl = _read_i32(ctx, d_flag, 1)
    if fl[0] != 0:
        raise Error("x_trees onehot_leaves: a row reached a node that is not a leaf column")
    ctx.enqueue_copy(dst_ptr=indices, src_buf=d_ind)
    ctx.enqueue_copy(dst_ptr=indptr, src_buf=d_ptr)
    ctx.enqueue_copy(dst_ptr=data, src_buf=d_val)
    ctx.synchronize()
    _ = d_nodes^
    _ = d_base^
    _ = d_col^
    _ = d_ind^
    _ = d_ptr^
    _ = d_val^
    _ = d_flag^


# ------------------------------------------------------ sample_indices --


def si_replace_kernel(res: MutPointer[Int32, MutAnyOrigin], n_draw: Int64, base: UInt64, n_pool: UInt64):
    """With replacement: res[k] = draw(base, k) mod n_pool (DEVIATION 5600)."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while k < Int(n_draw):
        res.unsafe_store(k, Int32(Int(draw(base, k) % n_pool)))
        k += stride


def si_key_kernel(key: MutPointer[UInt64, MutAnyOrigin], n: Int64, base: UInt64):
    """key[i] = draw(base, i) >> 11 (53 bits)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        key.unsafe_store(i, draw(base, i) >> 11)
        i += stride


def si_hist_kernel(
    key: MutPointer[UInt64, MutAnyOrigin], n: Int64, prefix: MutPointer[UInt64, MutAnyOrigin], pass_: Int64,
    hist: MutPointer[Int32, MutAnyOrigin],
):
    """Radix pass `pass_` (digit shift 48 - 8 pass_): every key whose bits
    above the digit equal the selected prefix's adds 1 to its digit's bin
    (integer atomics, order-free)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var sh = UInt64(48 - 8 * Int(pass_))
    var pre = prefix.unsafe_load(Int(pass_))
    while i < Int(n):
        var k = key.unsafe_load(i)
        if (k >> (sh + 8)) == (pre >> (sh + 8)):
            _ = Atomic.fetch_add(hist.unsafe_offset(Int(pass_) * SI_DIGITS + Int((k >> sh) & UInt64(0xFF))), Int32(1))
        i += stride


def si_pick_kernel(
    hist: MutPointer[Int32, MutAnyOrigin], prefix: MutPointer[UInt64, MutAnyOrigin],
    want: MutPointer[Int32, MutAnyOrigin], pass_: Int64,
):
    """One block of `SI_DIGITS` threads: the bin b whose cumulative count
    first reaches `want` (the rank still sought) extends the prefix by b and
    leaves want - (count below b) for the next pass. State is double
    buffered (pass p reads slot p, the one picking thread writes slot
    p + 1), so no thread reads a word another writes."""
    var b = Int(thread_idx.x)
    if b >= SI_DIGITS:
        return
    var p = Int(pass_)
    var wnt = Int(want.unsafe_load(p))
    var cum = 0
    for q in range(b):
        cum += Int(hist.unsafe_load(p * SI_DIGITS + q))
    var h = Int(hist.unsafe_load(p * SI_DIGITS + b))
    if cum < wnt and wnt <= cum + h:
        prefix.unsafe_store(p + 1, prefix.unsafe_load(p) | (UInt64(b) << UInt64(48 - 8 * p)))
        want.unsafe_store(p + 1, Int32(wnt - cum))


def si_tie_count_kernel(
    key: MutPointer[UInt64, MutAnyOrigin], n: Int64, n_chunks: Int64, prefix: MutPointer[UInt64, MutAnyOrigin],
    cnt: MutPointer[Int32, MutAnyOrigin],
):
    """One thread per chunk: how many keys equal the selected key."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var kstar = prefix.unsafe_load(SI_PASSES)
    while c < Int(n_chunks):
        var k = Int32(0)
        for i in range(c * WS_CHUNK, min((c + 1) * WS_CHUNK, Int(n))):
            if key.unsafe_load(i) == kstar:
                k += 1
        cnt.unsafe_store(c, k)
        c += stride


def si_mark_kernel(
    key: MutPointer[UInt64, MutAnyOrigin], n: Int64, n_chunks: Int64, prefix: MutPointer[UInt64, MutAnyOrigin],
    want: MutPointer[Int32, MutAnyOrigin], scan: MutPointer[Int32, MutAnyOrigin], keep: MutPointer[Int32, MutAnyOrigin],
):
    """One thread per chunk: keep[i] = key < K*, or key == K* and its rank
    among the ties (index order, from the scanned chunk counts) is below the
    ties still wanted."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var kstar = prefix.unsafe_load(SI_PASSES)
    var wnt = Int(want.unsafe_load(SI_PASSES))
    while c < Int(n_chunks):
        var r = 0 if c == 0 else Int(scan.unsafe_load(c - 1))
        for i in range(c * WS_CHUNK, min((c + 1) * WS_CHUNK, Int(n))):
            var k = key.unsafe_load(i)
            var kp = Int32(0)
            if k < kstar:
                kp = Int32(1)
            elif k == kstar:
                if r < wnt:
                    kp = Int32(1)
                r += 1
            keep.unsafe_store(i, kp)
        c += stride


def sample_indices_device(
    res: MutPointer[Int32, MutUntrackedOrigin], n_pool: Int, n_draw: Int, replace: Bool, seed: Int, stream: Int,
) raises:
    """`ops.sample_indices` on the device, the same law and refusal. With
    replacement: one thread per draw. Without: the n_draw smallest
    (key, index) pairs, key_i = draw(base, i) >> 11, in ascending index
    order (`KeySelect`)."""
    if n_pool <= 0 or n_draw < 0 or (not replace and n_draw > n_pool):
        raise Error("x_trees sample_indices: need n_pool > 0 and 0 <= n_draw (<= n_pool without replacement)")
    if n_draw == 0:
        return
    var ctx = _ctx()
    var base = stream_base(seed, stream)
    if replace:
        var d_res = ctx.enqueue_create_buffer[DType.int32](n_draw)
        ctx.enqueue_function[si_replace_kernel](
            d_res.unsafe_ptr(), Int64(n_draw), base, UInt64(n_pool), grid_dim=_blocks(n_draw), block_dim=OPS_TPB,
        )
        ctx.enqueue_copy(dst_ptr=res, src_buf=d_res)
        ctx.synchronize()
        _ = d_res^
        return
    var d_key = ctx.enqueue_create_buffer[DType.uint64](n_pool)
    ctx.enqueue_function[si_key_kernel](
        d_key.unsafe_ptr(), Int64(n_pool), base, grid_dim=_blocks(n_pool), block_dim=OPS_TPB)
    var d_rows = ctx.enqueue_create_buffer[DType.int32](n_draw)
    var select = KeySelect(ctx, n_pool)
    select.queue(ctx, d_key, n_draw, d_rows)
    ctx.enqueue_copy(dst_ptr=res, src_buf=d_rows)
    ctx.synchronize()
    _ = select^
    _ = d_key^
    _ = d_rows^


struct KeySelect(Movable):
    """`ops.smallest_keys` on the device, QUEUED ONLY: the rows of the n_draw smallest (key, row) pairs of n keys, of 56 bits
    at most, ascending. An exact radix select (seven 8-bit digit passes, integer-atomic histograms, a 256-thread pick per
    pass) finds the n_draw-th smallest key and how many of its ties to take; the ties go by row through chunk counts and a
    Hillis-Steele scan, and the kept rows, n_draw of them by construction, are written in row order from a second scan of the
    chunks' counts. ONE ROOM FOR A BAG: each member's selection fills it again in queue order, so the members wait for
    nothing between them. The owner names it, the keys and the rows past its own wait."""
    var n: Int
    var chunks: Int
    var hist: DeviceBuffer[DType.int32]
    var prefix: DeviceBuffer[DType.uint64]
    var want: DeviceBuffer[DType.int32]
    var a: DeviceBuffer[DType.int32]
    var b: DeviceBuffer[DType.int32]
    var keep: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.n = n
        self.chunks = ceildiv(n, WS_CHUNK)
        self.hist = ctx.enqueue_create_buffer[DType.int32](SI_PASSES * SI_DIGITS)
        self.prefix = ctx.enqueue_create_buffer[DType.uint64](SI_PASSES + 1)
        self.want = ctx.enqueue_create_buffer[DType.int32](SI_PASSES + 1)
        self.a = ctx.enqueue_create_buffer[DType.int32](self.chunks)
        self.b = ctx.enqueue_create_buffer[DType.int32](self.chunks)
        self.keep = ctx.enqueue_create_buffer[DType.int32](n)

    def _scanned(self, ctx: DeviceContext) raises -> Bool:
        """The inclusive sums of the chunk counts in `a`, queued; whether they end in `a` (else in `b`)."""
        var in_a = True
        var s = 1
        while s < self.chunks:  # driver-loop: over the scan's passes (log2 of the chunks)
            ctx.enqueue_function[cnt_scan_step_kernel](
                _dp(self.a) if in_a else _dp(self.b), _dp(self.b) if in_a else _dp(self.a), Int64(self.chunks), Int64(s),
                grid_dim=_blocks(self.chunks), block_dim=OPS_TPB,
            )
            in_a = not in_a
            s *= 2
        return in_a

    def queue(mut self, ctx: DeviceContext, d_key: DeviceBuffer[DType.uint64], n_draw: Int,
              d_rows: DeviceBuffer[DType.int32]) raises:
        """The selection of `d_key` into the first n_draw >= 1 words of `d_rows`, n_draw <= n."""
        self.hist.enqueue_fill(Int32(0))
        self.prefix.enqueue_fill(UInt64(0))
        self.want.enqueue_fill(Int32(n_draw))
        for p in range(SI_PASSES):  # driver-loop: over the digit passes
            ctx.enqueue_function[si_hist_kernel](
                _dp(d_key), Int64(self.n), _dp(self.prefix), Int64(p), _dp(self.hist), grid_dim=_blocks(self.n), block_dim=OPS_TPB,
            )
            ctx.enqueue_function[si_pick_kernel](
                _dp(self.hist), _dp(self.prefix), _dp(self.want), Int64(p), grid_dim=1, block_dim=SI_DIGITS,
            )
        ctx.enqueue_function[si_tie_count_kernel](
            _dp(d_key), Int64(self.n), Int64(self.chunks), _dp(self.prefix), _dp(self.a),
            grid_dim=_blocks(self.chunks), block_dim=OPS_TPB,
        )
        var ties_in_a = self._scanned(ctx)
        ctx.enqueue_function[si_mark_kernel](
            _dp(d_key), Int64(self.n), Int64(self.chunks), _dp(self.prefix), _dp(self.want),
            _dp(self.a) if ties_in_a else _dp(self.b), _dp(self.keep), grid_dim=_blocks(self.chunks), block_dim=OPS_TPB,
        )
        # (the kernel's key and the two words of a smallest key are for a selection that may keep nothing: unread, unwritten)
        ctx.enqueue_function[cmp_chunk_kernel](
            _dp(self.keep), Int64(self.n), Int64(self.chunks), _dp(self.a), _dp(d_key), Int32(0), _dp(self.prefix), _dp(self.hist),
            grid_dim=_blocks(self.chunks), block_dim=OPS_TPB,
        )
        var kept_in_a = self._scanned(ctx)
        ctx.enqueue_function[cmp_write_kernel](
            _dp(self.keep), Int64(self.n), Int64(self.chunks), _dp(self.a) if kept_in_a else _dp(self.b), _dp(d_rows),
            grid_dim=_blocks(self.chunks), block_dim=OPS_TPB,
        )


def clock_key_kernel(
    w: MutPointer[UInt64, MutAnyOrigin], n: Int64, base: UInt64, key: MutPointer[UInt64, MutAnyOrigin],
    met: MutPointer[Int32, MutAnyOrigin],
):
    """key[i] = the clock of row i in a weighted draw without replacement (ensemble/bag_draws.mojo `_weighted_into`):
    -log(u_i) / w_i, u_i in (0, 1] of the row's own counter draw, its top 56 bits; CLOCK_NEVER for a row of no weight.
    met[0]: the rows of a weight, counted by integer atomics."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        var wi = w.unsafe_load(i)
        var word = CLOCK_NEVER
        if _gt64(wi, SF64_ZERO):
            var u = sf64_sub(SF64_ONE, sf64_mul(sf64_from_int(Int(draw(base, i) >> 11)), _TWO_M53))
            var e = sf64_div(sf64_neg(sf64_log(u)), wi)
            word = (e >> 8) if _gt64(e, SF64_ZERO) else UInt64(0)
            _ = Atomic.fetch_add(met, Int32(1))
        key.unsafe_store(i, word)
        i += stride


def weighted_units_device(
    w: MutPointer[Float64, MutUntrackedOrigin], n: Int, dsts: List[Int], n_draw: Int, seed: Int, first: Int, replace: Bool,
    there: Int = 0, members: Int = 0,
) raises:
    """THE WEIGHTED DRAWS OF A BAG'S MEMBERS whose weights lie in a slot (lane w1177; ensemble/bag_draws.mojo `_weighted_into`
    over them, member after member): member u's `n_draw` row numbers, stream `first` + 2 u, into the int32 host words
    `dsts[u]`, which the bag keeps (`estimators_samples_`); or, `there` below 0, those of `members` members one after another
    into the slot of int32 words it names, and none comes home (an IsolationForest's, lane w1433). With replacement one
    cumulative sum for all; without, a clock a row for each. The weights are not moved. Every member is queued behind the one
    before: one wait for all, and that of the cumulative sum's refusals."""
    var ctx = _ctx()
    var d_w = _up_f64(ctx, w, n)
    var count = members if there < 0 else len(dsts)
    var d_rows = ctx.enqueue_create_buffer[DType.int32](max(1, n_draw * (count if there < 0 else 1)))
    var h_met = ctx.enqueue_create_host_buffer[DType.int32](1)
    h_met.unsafe_ptr().unsafe_store(0, Int32(n_draw))
    if replace:
        var d_cdf = ctx.enqueue_create_buffer[DType.uint64](max(1, n))
        weighted_cdf_on(ctx, d_w, n, d_cdf)
        for u in range(count):  # driver-loop: over the members (their draws, a launch each)
            var part = d_rows.create_sub_buffer[DType.int32](u * n_draw if there < 0 else 0, n_draw)
            weighted_draw_on(ctx, d_w, d_cdf, n, part, n_draw, seed, first + 2 * u)
            if there >= 0:
                ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dsts[u]), src_buf=part)
        ctx.synchronize()
        _ = d_cdf^
    else:
        var d_key = ctx.enqueue_create_buffer[DType.uint64](max(1, n))
        var d_met = _flags(ctx, 1)
        var select = KeySelect(ctx, n)
        for u in range(count):  # driver-loop: over the members (their clocks, and the selection)
            ctx.enqueue_function[clock_key_kernel](
                _dp(d_w), Int64(n), stream_base(seed, first + 2 * u), _dp(d_key), _dp(d_met),
                grid_dim=_blocks(n), block_dim=OPS_TPB,
            )
            if u == 0:  # (the rows of a weight are the same for every member: the count behind the first member's clocks)
                ctx.enqueue_copy(dst_buf=h_met, src_buf=d_met)
            var part = d_rows.create_sub_buffer[DType.int32](u * n_draw if there < 0 else 0, n_draw)
            select.queue(ctx, d_key, n_draw, part)
            if there >= 0:
                ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dsts[u]), src_buf=part)
        ctx.synchronize()
        _ = select^
        _ = d_met^
        _ = d_key^
    if Int(h_met.unsafe_ptr().unsafe_load(0)) < n_draw:
        raise Error("ValueError: Fewer non-zero entries in p than size")
    if there < 0 and count > 0:
        fold_x_emit(ctx, d_rows, there, count * n_draw)  # (waits)
    _ = h_met^
    _ = d_rows^
    _ = d_w^


def sample_units_device(dsts: List[Int], n_pool: Int, n_draw: Int, replace: Bool, seed: Int, first: Int) raises:
    """`sample_indices_device` for a bag's members without weights: member u's `n_draw` >= 1 row numbers, stream `first` +
    2 u, into the int32 host words `dsts[u]`. One wait for all; without replacement a selection each (`KeySelect`)."""
    if n_pool <= 0 or n_draw < 1 or (not replace and n_draw > n_pool):
        raise Error("x_trees sample_indices: need n_pool > 0 and 0 <= n_draw (<= n_pool without replacement)")
    var ctx = _ctx()
    var d_res = ctx.enqueue_create_buffer[DType.int32](n_draw)
    if not replace:
        var d_key = ctx.enqueue_create_buffer[DType.uint64](n_pool)
        var select = KeySelect(ctx, n_pool)
        for u in range(len(dsts)):  # driver-loop: over the members (a selection each)
            ctx.enqueue_function[si_key_kernel](
                d_key.unsafe_ptr(), Int64(n_pool), stream_base(seed, first + 2 * u), grid_dim=_blocks(n_pool), block_dim=OPS_TPB,
            )
            select.queue(ctx, d_key, n_draw, d_res)
            ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dsts[u]), src_buf=d_res)
        ctx.synchronize()
        _ = select^
        _ = d_key^
        _ = d_res^
        return
    for u in range(len(dsts)):  # driver-loop: over the members (their draws, a launch each)
        ctx.enqueue_function[si_replace_kernel](
            d_res.unsafe_ptr(), Int64(n_draw), stream_base(seed, first + 2 * u), UInt64(n_pool),
            grid_dim=_blocks(n_draw), block_dim=OPS_TPB,
        )
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dsts[u]), src_buf=d_res)
    ctx.synchronize()
    _ = d_res^


# ------------------------------------------- the meta-estimators' per-row stages (audit w550-a7a) --
# OneVsOneClassifier's vote (scikit-learn's `_ovr_decision_function`), OutputCodeClassifier's nearest code
# (`pairwise_distances_argmin` over the code book) and a threshold classifier's compare
# (`_threshold_scores_to_class_labels`): ONE BODY per row (`*_row`, @always_inline) over binary64 WORDS
# (core/soft_f64.mojo: correctly rounded IEEE; the Apple GPU has no float64), read by the device kernel (one thread
# per row) and by the host column's loop (rows over the host's cores), so the CPU and every GPU vendor give the same
# bits. Reached through the x_trees glue (XT_OVO_VOTE, XT_ECOC_NEAREST, XT_THRESHOLD_CODES;
# ensemble/ensemble_member.mojo THE MORE KINDS); were host-only loops of ensemble/meta_more_run.mojo.

comptime _SF64_THREE = UInt64(0x4008000000000000)
comptime _SF64_MAGNITUDE = UInt64(0x7FFFFFFFFFFFFFFF)


@always_inline
def _ovo_pair(i: Int, j: Int, k: Int) -> Int:
    """The index of class pair (i, j), i < j, in scikit-learn's order (0, 1), (0, 2), ..., (1, 2), ..."""
    return i * k - (i * (i + 1)) // 2 + (j - i - 1)


@always_inline
def _ovo_conf[W: DType](confs: MutPointer[Scalar[W], MutAnyOrigin], at: Int) -> UInt64:
    """A confidence as a float64's word: `W` uint64 one as it is, uint32 a float32's, widened exactly."""
    comptime if W == DType.uint64:
        return confs.unsafe_load(at).cast[DType.uint64]()
    else:
        return sf64_from_f32(bitcast[DType.float32](confs.unsafe_load(at).cast[DType.uint32]()))


@always_inline
def _ovo_said[W: DType](codes: MutPointer[Int32, MutAnyOrigin], confs: MutPointer[Scalar[W], MutAnyOrigin],
                        at: Int) -> Int32:
    """The code a pair's estimator predicted; for OVO_VOTE_BY_NUMBER, a regressor's, its number `confs[at]` where that is
    0 or 1 in the element type the regressor answers (`W` its word: uint64 a float64's, uint32 a float32's), and no code
    where it is another number (scikit-learn compares the predictions with 0 and 1)."""
    var said = codes.unsafe_load(at)
    if said != OVO_VOTE_BY_NUMBER:
        return said
    var word = _ovo_conf[W](confs, at)
    if word == SF64_ONE:
        return Int32(1)
    return Int32(0) if (word & _SF64_MAGNITUDE) == SF64_ZERO else said  # (0.0 and -0.0)


@always_inline
def ovo_vote_row[W: DType](codes: MutPointer[Int32, MutAnyOrigin], confs: MutPointer[Scalar[W], MutAnyOrigin], n: Int,
                           k: Int, r: Int, res: MutPointer[UInt64, MutAnyOrigin]):
    """`_ovr_decision_function` of row r: pair p's predicted code (codes[p * n + r]: 0 votes for its first class, 1
    for its second) and confidence (confs[p * n + r], `_ovo_conf`), class c's confidence sum taken in
    scikit-learn's pair order (+ as a pair's second class, which comes first in that order, then - as its first), then
    votes + sum / (3 (|sum| + 1)) into res[r * k + c]."""
    for c in range(k):
        var s = SF64_ZERO
        var votes = 0
        for i in range(c):
            var p = _ovo_pair(i, c, k)
            s = sf64_add(s, _ovo_conf[W](confs, p * n + r))
            if _ovo_said[W](codes, confs, p * n + r) == 1:
                votes += 1
        for j in range(c + 1, k):
            var p = _ovo_pair(c, j, k)
            s = sf64_sub(s, _ovo_conf[W](confs, p * n + r))
            if _ovo_said[W](codes, confs, p * n + r) == 0:
                votes += 1
        var den = sf64_mul(_SF64_THREE, sf64_add(s & _SF64_MAGNITUDE, SF64_ONE))
        res.unsafe_store(r * k + c, sf64_add(sf64_from_int(votes), sf64_div(s, den)))


@always_inline
def ecoc_nearest_row(scores: MutPointer[UInt64, MutAnyOrigin], book: MutPointer[UInt64, MutAnyOrigin], m: Int, k: Int,
                     r: Int) -> Int32:
    """The class whose code row (book, k x m) is nearest to row r of the code classifiers' answers (scores, n x m):
    the squared euclidean distance summed column by column in order (the argmin of the squares is the argmin of the
    distances), the first class on a tie."""
    var best = 0
    var top = SF64_ZERO
    for c in range(k):
        var d2 = SF64_ZERO
        for j in range(m):
            var diff = sf64_sub(scores.unsafe_load(r * m + j), book.unsafe_load(c * m + j))
            d2 = sf64_add(d2, sf64_mul(diff, diff))
        if c == 0 or sf64_lt(d2, top):
            top = d2
            best = c
    return Int32(best)


@always_inline
def threshold_row(s: UInt64, threshold: UInt64, neg: Int32, pos: Int32, strict: Int32) -> Int32:
    """`pos` where the score `s` >= threshold (`strict` 1: > threshold, OneVsOneClassifier's two-class predict), else
    `neg` (IEEE: a NaN on either side compares false)."""
    if sf64_is_nan(s) or sf64_is_nan(threshold):
        return neg
    if strict != 0:
        return pos if sf64_lt(threshold, s) else neg
    return neg if sf64_lt(s, threshold) else pos


def ovo_vote_kernel[W: DType](codes: MutPointer[Int32, MutAnyOrigin], confs: MutPointer[Scalar[W], MutAnyOrigin],
                              n: Int64, k: Int64, res: MutPointer[UInt64, MutAnyOrigin]):
    """`ovo_vote_row`, one thread per row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        ovo_vote_row[W](codes, confs, Int(n), Int(k), i, res)
        i += stride


def ecoc_nearest_kernel(scores: MutPointer[UInt64, MutAnyOrigin], book: MutPointer[UInt64, MutAnyOrigin], n: Int64,
                        m: Int64, k: Int64, res: MutPointer[Int32, MutAnyOrigin]):
    """`ecoc_nearest_row`, one thread per row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        res.unsafe_store(i, ecoc_nearest_row(scores, book, Int(m), Int(k), i))
        i += stride


def threshold_codes_kernel(scores: MutPointer[UInt64, MutAnyOrigin], n: Int64, width: Int64, col: Int64,
                           thresholds: MutPointer[UInt64, MutAnyOrigin], count: Int64, neg: Int32, pos: Int32,
                           strict: Int32, res: MutPointer[Int32, MutAnyOrigin]):
    """`threshold_row`, one thread per (threshold, row): res[q * n + r] from score r (column `col` of a row of `width`
    words) against threshold q."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var rows = Int(n)
    while i < rows * Int(count):
        var q = i // rows
        var r = i - q * rows
        res.unsafe_store(i, threshold_row(scores.unsafe_load(r * Int(width) + Int(col)), thresholds.unsafe_load(q), neg,
                                          pos, strict))
        i += stride


def ovo_vote_device[D: DType](codes: MutPointer[Int32, MutUntrackedOrigin],
                              confs: MutPointer[Scalar[D], MutUntrackedOrigin], n: Int, k: Int,
                              res: MutPointer[Float64, MutUntrackedOrigin]) raises:
    """`ovo_vote_row` over n rows on the device: codes int32 and confs of `D`, float32 or float64, pair-major
    (k (k - 1) / 2 x n), res float64 n x k."""
    comptime W = DType.uint64 if D == DType.float64 else DType.uint32
    if n <= 0:
        return
    var count = (k * (k - 1) // 2) * n
    var ctx = _ctx()
    var d_codes = _up_i32(ctx, codes, count)
    var d_confs = ctx.enqueue_create_buffer[W](max(1, count))
    if count > 0:
        ctx.enqueue_copy(dst_buf=d_confs, src_ptr=confs.unsafe_bitcast[Scalar[W]]())
    var d_res = ctx.enqueue_create_buffer[DType.uint64](max(1, n * k))
    ctx.enqueue_function[ovo_vote_kernel[W]](
        _dp(d_codes), _dp(d_confs), Int64(n), Int64(k), _dp(d_res), grid_dim=_blocks(n),
        block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res.unsafe_bitcast[UInt64](), src_buf=d_res)
    ctx.synchronize()
    _ = d_codes^
    _ = d_confs^
    _ = d_res^


def ecoc_nearest_device(scores: MutPointer[Float64, MutUntrackedOrigin], book: MutPointer[Float64, MutUntrackedOrigin],
                        n: Int, m: Int, k: Int, res: MutPointer[Int32, MutUntrackedOrigin]) raises:
    """`ecoc_nearest_row` over n rows on the device: scores float64 n x m, book float64 k x m, res int32 n."""
    if n <= 0:
        return
    var ctx = _ctx()
    var d_scores = _up_f64(ctx, scores, n * m)
    var d_book = _up_f64(ctx, book, k * m)
    var d_res = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[ecoc_nearest_kernel](
        _dp(d_scores), _dp(d_book), Int64(n), Int64(m), Int64(k), _dp(d_res),
        grid_dim=_blocks(n), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res, src_buf=d_res)
    ctx.synchronize()
    _ = d_scores^
    _ = d_book^
    _ = d_res^


def threshold_codes_device(scores: MutPointer[Float64, MutUntrackedOrigin], n: Int, width: Int, col: Int,
                           thresholds: MutPointer[Float64, MutUntrackedOrigin], count: Int, neg: Int, pos: Int,
                           strict: Int, res: MutPointer[Int32, MutUntrackedOrigin]) raises:
    """`threshold_row` over n rows and `count` thresholds on the device: scores float64 n x width (column `col` read),
    thresholds float64 count, res int32 count x n (threshold-major). One upload, one launch, one read back, whatever
    the threshold count."""
    if n <= 0 or count <= 0:
        return
    var ctx = _ctx()
    var d_scores = _up_f64(ctx, scores, n * width)
    var d_thresholds = _up_f64(ctx, thresholds, count)
    var d_res = ctx.enqueue_create_buffer[DType.int32](n * count)
    ctx.enqueue_function[threshold_codes_kernel](
        _dp(d_scores), Int64(n), Int64(width), Int64(col), _dp(d_thresholds), Int64(count),
        Int32(neg), Int32(pos), Int32(strict), _dp(d_res), grid_dim=_blocks(n * count), block_dim=OPS_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res, src_buf=d_res)
    ctx.synchronize()
    _ = d_scores^
    _ = d_thresholds^
    _ = d_res^


def ovo_vote_host[D: DType](codes: MutPointer[Int32, MutUntrackedOrigin],
                            confs: MutPointer[Scalar[D], MutUntrackedOrigin], n: Int, k: Int,
                            res: MutPointer[Float64, MutUntrackedOrigin]):
    """The host column of `ovo_vote_device`: the same `ovo_vote_row`, rows over the host's cores."""
    comptime W = DType.uint64 if D == DType.float64 else DType.uint32
    var codes_at = Int(codes)
    var confs_at = Int(confs)
    var res_at = Int(res)
    var tasks = max(host_predict_task_count_work(n, 48 * n * max(k * k, 1)), 1)  # (a binary64 add in integers a pair)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm codes_at, imm confs_at, imm res_at, imm n, imm k, imm chunk}:
        var c = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=codes_at)
        var f = MutPointer[Scalar[W], MutAnyOrigin](unsafe_from_address=confs_at)
        var o = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=res_at)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            ovo_vote_row[W](c, f, n, k, r, o)

    if n > 0:
        host_parallelize(task, tasks)


def ecoc_nearest_host(scores: MutPointer[Float64, MutUntrackedOrigin], book: MutPointer[Float64, MutUntrackedOrigin],
                      n: Int, m: Int, k: Int, res: MutPointer[Int32, MutUntrackedOrigin]):
    """The host column of `ecoc_nearest_device`: the same `ecoc_nearest_row`, rows over the host's cores."""
    var scores_at = Int(scores)
    var book_at = Int(book)
    var res_at = Int(res)
    var tasks = max(host_predict_task_count_work(n, 128 * n * max(k * m, 1)), 1)  # (two adds and a product in integers)
    var chunk = host_predict_chunk(n, tasks)

    def task(unit: Int) {imm scores_at, imm book_at, imm res_at, imm n, imm m, imm k, imm chunk}:
        var s = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=scores_at)
        var b = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=book_at)
        var o = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=res_at)
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            o.unsafe_store(r, ecoc_nearest_row(s, b, m, k, r))

    if n > 0:
        host_parallelize(task, tasks)


def threshold_codes_host(scores: MutPointer[Float64, MutUntrackedOrigin], n: Int, width: Int, col: Int,
                         thresholds: MutPointer[Float64, MutUntrackedOrigin], count: Int, neg: Int, pos: Int,
                         strict: Int, res: MutPointer[Int32, MutUntrackedOrigin]):
    """The host column of `threshold_codes_device`: the same `threshold_row`, the (threshold, row) words over the
    host's cores."""
    var scores_at = Int(scores)
    var thresholds_at = Int(thresholds)
    var res_at = Int(res)
    var lo = Int32(neg)
    var hi = Int32(pos)
    var st = Int32(strict)
    var total = n * count
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def task(unit: Int) {imm scores_at, imm thresholds_at, imm res_at, imm n, imm width, imm col, imm total, imm lo,
                         imm hi, imm st, imm chunk}:
        var s = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=scores_at)
        var t = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=thresholds_at)
        var o = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=res_at)
        for i in range(unit * chunk, min((unit + 1) * chunk, total)):  # native data loop (one host task's words)
            var q = i // n
            var r = i - q * n
            o.unsafe_store(i, threshold_row(s.unsafe_load(r * width + col), t.unsafe_load(q), lo, hi, st))

    if total > 0:
        host_parallelize(task, tasks)
