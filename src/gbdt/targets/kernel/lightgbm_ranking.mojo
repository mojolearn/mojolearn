# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Device-resident grouped ranking. One workspace serves a fixed ordered training pool.

Keys are sorted by descending score, then stably by query. The existing device radix
sort carries document indices, giving equal scores their original order without atomics;
PFound's sort starts from the documents by relevance, which orders its equal scores.
Every stage, including the final metric reduction, stays on the selected device.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.stable_radix_sort import key_bits_for, stable_radix_bsum_len, stable_radix_counts_len, stable_radix_sort_pairs_u32
from gbdt.targets.lightgbm_ranking import (
    LR_CUTOFF, LR_PLANES, RF, RU, RankStages, RankView, lambda_derivatives, rank_ideal, rank_ndcg, rank_pfound, rank_row,
    rank_sort_key, xe_derivatives, query_softmax,
)
from gbdt.targets.ranking_options import OBJECTIVE_LAMBDARANK, OBJECTIVE_RANK_XENDCG, OBJECTIVE_QUERY_SOFTMAX

comptime RANK_THREADS = 128


@always_inline
def _dp[dt: DType](b: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    # a device buffer's pointer as the RF/RU argument RankView takes (its origin is the buffer's otherwise)
    return MutPointer[Scalar[dt], MutAnyOrigin](unsafe_from_address=Int(b.unsafe_ptr()))


def _rank_rows_kernel[phase: Int](
    labels: RF, scores: RF, weights: RF, offsets: RU, sizes: RU, qids: RU, order: RU, second: RU,
    scratch: RF, direction: RF, hessian: RF, rows: Int32, groups: Int32, seed: UInt32, iteration: UInt32,
    weighted: Int32, count: Int32, arg: Int32, width: Int32, col: Int32,
):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row < Int(count):
        var a = RankView(labels, scores, weights, offsets, sizes, qids, order, second, scratch, direction, hessian,
                         Int(rows), Int(groups), Int(seed), Int(iteration), weighted != 0)
        rank_row[phase](a, row, Int(arg), Int(width), Int(col))


def _keys_kernel[grouped: Bool, descending: Bool](src: RF, qids: RU, keys: RU, order: RU, count: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row < Int(count):
        comptime if grouped:
            keys[unsafe_offset=row] = qids[unsafe_offset=Int(order[unsafe_offset=row])]
        else:
            keys[unsafe_offset=row] = rank_sort_key[descending](src[unsafe_offset=row])
            order[unsafe_offset=row] = UInt32(row)


def _keys_from_kernel(src: RF, start: RU, keys: RU, order: RU, count: Int32):
    # the rows enter the sort in the order `start` holds, which the stable sort keeps among equal keys
    var pos = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if pos < Int(count):
        var row = start[unsafe_offset=pos]
        keys[unsafe_offset=pos] = rank_sort_key(src[unsafe_offset=Int(row)])
        order[unsafe_offset=pos] = row


struct LightGBMRankWorkspace(RankStages, Movable):
    var ctx: DeviceContext
    var n: Int
    var groups: Int
    var largest: Int
    var ideal_cutoff: Int
    var scratch: DeviceBuffer[DType.float32]
    var order: DeviceBuffer[DType.uint32]
    var other: DeviceBuffer[DType.uint32]
    var keys: DeviceBuffer[DType.uint32]
    var temp_keys: DeviceBuffer[DType.uint32]
    var counts: DeviceBuffer[DType.int32]
    var block_sums: DeviceBuffer[DType.int32]
    #: the rows by label, lowest first (equal labels in their given order): made by the first `order_by[_, True]`
    var by_label: Optional[DeviceBuffer[DType.uint32]]

    def __init__(out self, ctx: DeviceContext, n_rows: Int, n_queries: Int, max_group_size: Int = 0) raises:
        if n_rows < 1 or n_rows > 2147483647 or n_queries < 1 or n_queries > n_rows:
            raise Error("LightGBM ranking needs positive query sizes covering the input rows")
        self.ctx = ctx.copy()
        self.n = n_rows
        self.groups = n_queries
        # For positive contiguous groups, the largest can hold at most n - (Q - 1).
        self.largest = max_group_size if max_group_size > 0 else n_rows - n_queries + 1
        self.ideal_cutoff = 0
        self.scratch = ctx.enqueue_create_buffer[DType.float32](LR_PLANES * n_rows)
        self.order = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.other = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.keys = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.temp_keys = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.counts = ctx.enqueue_create_buffer[DType.int32](stable_radix_counts_len(n_rows))
        self.block_sums = ctx.enqueue_create_buffer[DType.int32](stable_radix_bsum_len(n_rows))
        self.by_label = Optional[DeviceBuffer[DType.uint32]]()

    def rows[phase: Int](mut self, a: RankView, count: Int, arg: Int, width: Int, col: Int) raises:
        self.ctx.enqueue_function[_rank_rows_kernel[phase]](
            rebind[RF](a.labels), rebind[RF](a.scores), rebind[RF](a.weights), rebind[RU](a.offsets),
            rebind[RU](a.sizes), rebind[RU](a.qids), rebind[RU](a.order), rebind[RU](a.second), rebind[RF](a.scratch),
            rebind[RF](a.direction), rebind[RF](a.hessian), Int32(a.n), Int32(a.groups), UInt32(a.seed), UInt32(a.iteration),
            Int32(1 if a.weighted else 0), Int32(count), Int32(arg), Int32(width), Int32(col),
            grid_dim=(count + RANK_THREADS - 1) // RANK_THREADS, block_dim=RANK_THREADS,
        )

    def order_by[labels: Bool, low_label_first: Bool](mut self, a: RankView) raises:
        var src = rebind[RF](a.labels if labels else a.scores)
        var qids = rebind[RU](a.qids)
        var order = rebind[RU](a.order)
        var blocks = (a.n + RANK_THREADS - 1) // RANK_THREADS
        comptime if low_label_first:
            if not self.by_label:  # once per workspace: its labels do not change
                var made = self.ctx.enqueue_create_buffer[DType.uint32](a.n)
                self.ctx.enqueue_function[_keys_kernel[False, False]](
                    rebind[RF](a.labels), qids, self.keys.unsafe_ptr(), made.unsafe_ptr(), Int32(a.n),
                    grid_dim=blocks, block_dim=RANK_THREADS)
                stable_radix_sort_pairs_u32(self.ctx, a.n, 32, self.keys, made, self.temp_keys, self.other,
                                            self.counts, self.block_sums)
                self.by_label = Optional(made^)
            self.ctx.enqueue_function[_keys_from_kernel](src, self.by_label.value().unsafe_ptr(),
                                                         self.keys.unsafe_ptr(), order, Int32(a.n),
                                                         grid_dim=blocks, block_dim=RANK_THREADS)
        else:
            self.ctx.enqueue_function[_keys_kernel[False, True]](src, qids, self.keys.unsafe_ptr(), order, Int32(a.n),
                                                                 grid_dim=blocks, block_dim=RANK_THREADS)
        stable_radix_sort_pairs_u32(self.ctx, a.n, 32, self.keys, self.order, self.temp_keys, self.other,
                                    self.counts, self.block_sums)
        if a.groups > 1:
            self.ctx.enqueue_function[_keys_kernel[True, True]](src, qids, self.keys.unsafe_ptr(), order, Int32(a.n),
                                                                grid_dim=blocks, block_dim=RANK_THREADS)
            stable_radix_sort_pairs_u32(self.ctx, a.n, key_bits_for(a.groups - 1), self.keys, self.order,
                                        self.temp_keys, self.other, self.counts, self.block_sums)


def launch_lightgbm_ranking(
    ctx: DeviceContext, mut ws: LightGBMRankWorkspace, objective: Int, mut targets: DeviceBuffer[DType.float32],
    mut scores: DeviceBuffer[DType.float32], mut weights: DeviceBuffer[DType.float32], has_weights: Bool,
    mut offsets: DeviceBuffer[DType.uint32], mut sizes: DeviceBuffer[DType.uint32], mut qids: DeviceBuffer[DType.uint32],
    n_rows: Int, n_queries: Int, seed: Int, iteration: Int,
    mut directions: DeviceBuffer[DType.float32], mut hessians: DeviceBuffer[DType.float32],
) raises:
    if n_rows != ws.n or n_queries != ws.groups:
        raise Error("LightGBM ranking workspace does not match this pool")
    var a = RankView(_dp(targets), _dp(scores), _dp(weights), _dp(offsets),
                     _dp(sizes), _dp(qids), _dp(ws.order), _dp(ws.other),
                     _dp(ws.scratch), _dp(directions), _dp(hessians), n_rows, n_queries,
                     seed, iteration, has_weights)
    var largest = ws.largest
    if objective == OBJECTIVE_LAMBDARANK:
        if ws.ideal_cutoff != LR_CUTOFF:
            rank_ideal(ws, a, largest)
            ws.ideal_cutoff = LR_CUTOFF
        lambda_derivatives(ws, a, largest)
    elif objective == OBJECTIVE_QUERY_SOFTMAX:
        query_softmax[LightGBMRankWorkspace, False](ws, a, largest)
    elif objective == OBJECTIVE_RANK_XENDCG:
        xe_derivatives(ws, a, largest)
    else:
        raise Error("unknown grouped LightGBM objective")


def launch_lightgbm_ndcg(
    ctx: DeviceContext, mut ws: LightGBMRankWorkspace, mut targets: DeviceBuffer[DType.float32],
    mut scores: DeviceBuffer[DType.float32], mut offsets: DeviceBuffer[DType.uint32],
    mut sizes: DeviceBuffer[DType.uint32], mut qids: DeviceBuffer[DType.uint32], n_rows: Int, n_queries: Int,
    mut result: DeviceBuffer[DType.float32], cutoff: Int = LR_CUTOFF,
) raises:
    if n_rows != ws.n or n_queries != ws.groups:
        raise Error("LightGBM ranking workspace does not match this pool")
    var a = RankView(_dp(targets), _dp(scores), _dp(targets), _dp(offsets),
                     _dp(sizes), _dp(qids), _dp(ws.order), _dp(ws.other),
                     _dp(ws.scratch), _dp(result), _dp(result), n_rows, n_queries, 0, 0, False)
    var largest = ws.largest
    if ws.ideal_cutoff != cutoff:
        rank_ideal(ws, a, largest, cutoff)
        ws.ideal_cutoff = cutoff
    rank_ndcg(ws, a, largest, cutoff)


def launch_ranking_metric[reuse_terms: Bool = False](
    ctx: DeviceContext, mut ws: LightGBMRankWorkspace, objective: Int, mut targets: DeviceBuffer[DType.float32],
    mut scores: DeviceBuffer[DType.float32], mut weights: DeviceBuffer[DType.float32], weighted: Bool,
    mut offsets: DeviceBuffer[DType.uint32], mut sizes: DeviceBuffer[DType.uint32], mut qids: DeviceBuffer[DType.uint32],
    n: Int, groups: Int, mut result: DeviceBuffer[DType.float32], cutoff: Int = LR_CUTOFF,
    pfound_top: Int = 0, pfound_decay: Float32 = Float32(0),
) raises:
    """The objective's metric; or, with `pfound_top` not 0 (lane w1068: a held-out set under eval_metric='PFound'),
    PFound over that many positions (-1: all), `weights` then the rows' subgroup codes when `weighted`."""
    if pfound_top == 0 and objective != OBJECTIVE_QUERY_SOFTMAX:
        launch_lightgbm_ndcg(ctx, ws, targets, scores, offsets, sizes, qids, n, groups, result, cutoff)
        return
    if n != ws.n or groups != ws.groups:
        raise Error("ranking workspace does not match this pool")
    var a = RankView(_dp(targets), _dp(scores), _dp(weights), _dp(offsets),
                     _dp(sizes), _dp(qids), _dp(ws.order), _dp(ws.other),
                     _dp(ws.scratch), _dp(result), _dp(result), n, groups, 0, 0, weighted)
    if pfound_top != 0:
        rank_pfound(ws, a, pfound_top, pfound_decay)
        return
    var largest = ws.largest
    query_softmax[LightGBMRankWorkspace, True, reuse_terms](ws, a, largest)
