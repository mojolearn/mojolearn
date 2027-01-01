# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): the array work of
permutation_importance and partial_dependence on the device (lane w830, 2026-12-24; x_prep/inspection_device.mojo;
model_selection/inspection_run.mojo asks). No import, no state: the numbers, moved unchanged out of
core/transport_abi.mojo (lane w1371), imported by the wrappers that ask (core/member_device_io.mojo) and by the store
that answers (x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo) only. Same shippers as
XP_DEV_CREATE."""

#: a slot of repeats x m int32 row numbers, each repeat a shuffle of the one before (stream + r of the seed)
comptime XP_DEV_SHUFFLES = 14      # (none)                           i: [dst_id, m, repeats, seed, stream] -> 0
#: `count` copies of a slot's m x d rows, k columns of each replaced: words[b k + j] is a value's float32 bits, or with
#: table_id >= 0 the repeat whose row numbers pick X's own values
comptime XP_DEV_REPLACED = 15      # a: [cols int32, words uint32]    i: [src_id, m, d, dst_id, k, count, table_id] -> 0
#: the average over each block's n rows of `outs` columns of an answer, then the weights' sum (float64)
comptime XP_DEV_AVERAGES = 16      # a: [values, weights f32 / 0, dst f64]  i: [n, cols, take, outs, count, AVERAGES_*] -> 0
#: where the answer lies: float64 in host memory, or on the device, float32 or float64 (lane w1442)
comptime AVERAGES_AT_HOME = 0
comptime AVERAGES_F32_THERE = 1
comptime AVERAGES_F64_THERE = 2
#: fitted trees walked at grid points: a: [offsets, column, threshold, left, share, mean, below, features, grid, dst]
comptime XP_DEV_TREE_WALK = 17     # i: [trees, nodes, width, nf, points, cap, divisor_bits] -> 0
#: a slot of 2 n words: one column of a slot ascending (missing values last), then its distinct values; info: how many
#: are distinct, how many are numbers
comptime XP_DEV_SORTED = 18        # a: [info int32 x 2]              i: [src_id, n, d, col]   -> slot id
#: words [first, first + n_words) and, with other >= 0, [other, other + n_words) behind them, at one wait
comptime XP_DEV_READ_PART = 19     # a: [dst]                         i: [id, first, n_words, other]  -> 0
