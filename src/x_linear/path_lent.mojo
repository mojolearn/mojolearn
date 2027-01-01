# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COORDINATE-DESCENT PATH THAT STAYS ON THE DEVICE (x_linear/linear_fn_entry.mojo `_op_cd_path`, a call lent an array there):
lasso_path's and enet_path's answers made from the fit's record (x_linear/cd.mojo `ecv_path_words`) where it lies, as the
host's loops make them. One launch an answer and one wait a call; no state.

AND THE POOLS OF AN ORDERED ISOTONIC FIT (`pools_there`, lane w1402; `_op_scipy_isotonic`): the same of its record
(x_linear/isotonic.mojo ISO_ORDERED_POOLS). How many pools there are, one word, is read on the host: two answers are that long."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from core.d64_words import ddiv, dfrom_f32, dfrom_int
from core.device_lent import LentAnswers, device_view, device_answer_end, device_words_copy, words_home
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from core.session_context import sequence_ctx
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _thread() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def path_turn_kernel(record: _F32P, dst: _F32P, rows: Int32, cols: Int32):
    """One number a thread: the record's `cols` points of `rows` numbers each, a point a column."""
    var t = _thread()
    while t < Int(rows) * Int(cols):
        var j = t // Int(cols)
        dst[unsafe_offset=t] = record[unsafe_offset=(t - j * Int(cols)) * Int(rows) + j]
        t += Int(grid_dim.x) * Int(block_dim.x)  # (past the largest grid a thread takes the number a whole launch further on)


def path_gap_kernel(record: _F32P, dst: _U64P, count: Int32, n: Int64):
    """One alpha a thread: its duality gap over the rows, in float64."""
    var k = _thread()
    if k < Int(count):
        dst[unsafe_offset=k] = ddiv(dfrom_f32(record[unsafe_offset=k]), dfrom_int(Int(n)))


def path_iters_kernel(record: _F32P, dst: _I64P, count: Int32):
    """One alpha a thread: its sweeps, a whole number."""
    var k = _thread()
    if k < Int(count):
        dst[unsafe_offset=k] = Int64(record[unsafe_offset=k])


def pool_starts_kernel(firsts: _I32P, dst: _I64P, pools: Int32, n: Int32):
    """One pool a thread: its first row; after the last pool, n."""
    var k = _thread()
    while k <= Int(pools):
        if k < Int(pools):
            dst[unsafe_offset=k] = Int64(firsts[unsafe_offset=k])
        else:
            dst[unsafe_offset=k] = Int64(n)
        k += Int(grid_dim.x) * Int(block_dim.x)


def pools_there(record: Int, n: Int, mut fields: List[ResultArray]) raises:
    """`_op_scipy_isotonic`'s fields of n >= 1 rows from the record at device `record`: the fitted values, the pools' weights
    from word n, their first rows (int32) from word 2 n, and their count (int32) at word 3 n."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var pools = Int(words_home[DType.int32](record + 12 * n, 1)[0])  # (the run's own word: waits)
        var made = LentAnswers(True)
        var values = made.alloc(4 * n)
        var weights = made.alloc(4 * pools)
        var starts = made.alloc(8 * (pools + 1))
        device_words_copy(ctx, values, record, n, MEMBER_F32, False)
        device_words_copy(ctx, weights, record + 4 * n, pools, MEMBER_F32, False)
        var firsts = device_view[DType.int32](ctx, record + 8 * n, pools)
        var starts_to = device_view[DType.int64](ctx, starts, pools + 1)
        ctx.enqueue_function[pool_starts_kernel](
            firsts.unsafe_ptr(), starts_to.unsafe_ptr(), Int32(pools), Int32(n), grid_dim=_grid(pools + 1), block_dim=_TPB)
        ctx.synchronize()
        _ = firsts^  # views, read and written by the work above
        _ = starts_to^
        fields.append(made.field(0, String("x"), MEMBER_F32, [n]))
        fields.append(made.field(1, String("weights"), MEMBER_F32, [pools]))
        fields.append(made.field(2, String("blocks"), MEMBER_I64, [pools + 1]))


def path_answers_there(record: Int, alphas_at: Int, base: Int, n: Int, d: Int, count: Int, iters: Bool,
                       mut fields: List[ResultArray]) raises:
    """`_op_cd_path`'s fields of a path of `count` >= 1 alphas over d >= 1 features from the record at device `record`: the
    alphas at `alphas_at`, the coefficients, the gaps and the sweeps from `base` on."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var made = LentAnswers(True)
        var alphas = made.alloc(4 * count)
        var coefs = made.alloc(4 * d * count)
        var gaps = made.alloc(8 * count)
        var words = device_view[DType.float32](ctx, record, base + count * d + 2 * count)
        # (the alphas are a turned record of one row)
        var alphas_from = words.create_sub_buffer[DType.float32](alphas_at, count)
        var alphas_to = device_view[DType.float32](ctx, alphas, count)
        ctx.enqueue_copy(dst_buf=alphas_to, src_buf=alphas_from)
        var points = words.create_sub_buffer[DType.float32](base, count * d)
        var coefs_to = device_view[DType.float32](ctx, coefs, d * count)
        ctx.enqueue_function[path_turn_kernel](
            points.unsafe_ptr(), coefs_to.unsafe_ptr(), Int32(d), Int32(count), grid_dim=_grid(d * count), block_dim=_TPB)
        var gaps_from = words.create_sub_buffer[DType.float32](base + count * d, count)
        var gaps_to = device_view[DType.uint64](ctx, gaps, count)
        ctx.enqueue_function[path_gap_kernel](
            gaps_from.unsafe_ptr(), gaps_to.unsafe_ptr(), Int32(count), Int64(max(n, 1)), grid_dim=_grid(count), block_dim=_TPB)
        device_answer_end(ctx, alphas, count, MEMBER_F32, False)
        device_answer_end(ctx, coefs, d * count, MEMBER_F32, False)
        if iters:
            var sweeps = made.alloc(8 * count)
            var sweeps_from = words.create_sub_buffer[DType.float32](base + count * d + count, count)
            var sweeps_to = device_view[DType.int64](ctx, sweeps, count)
            ctx.enqueue_function[path_iters_kernel](
                sweeps_from.unsafe_ptr(), sweeps_to.unsafe_ptr(), Int32(count), grid_dim=_grid(count), block_dim=_TPB)
            _ = sweeps_from^
            _ = sweeps_to^
        device_answer_end(ctx, gaps, count, MEMBER_F64)  # (the call's one wait)
        _ = alphas_from^  # views, read and written by the work above
        _ = alphas_to^
        _ = points^
        _ = coefs_to^
        _ = gaps_from^
        _ = gaps_to^
        _ = words^
        fields.append(made.field(0, String("alphas"), MEMBER_F32, [count]))
        fields.append(made.field(1, String("coefs"), MEMBER_F32, [d, count]))
        fields.append(made.field(2, String("dual_gaps"), MEMBER_F64, [count]))
        if iters:
            fields.append(made.field(3, String("n_iters"), MEMBER_I64, [count]))
