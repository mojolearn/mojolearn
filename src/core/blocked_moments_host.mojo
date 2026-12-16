# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the CPU host binding through decomposition/host/pca_oracle.mojo.
"""The host column of `core/blocked_moments.mojo` (lane classical-decomp,
2026-10-07): the same leaves, the same per-leaf chains and sub-chain order,
the same binary-counter levels and the same scalar operations
(`core/blocked_moments_ops.mojo`), run in loops. GPU free."""
from core.blocked_moments_ops import (
    BM_GRAM_MEAN_CHAINS,
    BM_MAX_LEVELS,
    BM_TPB,
    bm_add,
    bm_div,
    bm_fma,
    bm_leaf_count,
    bm_mean_leaf_rows,
    bm_onepass_leaf_rows,
    bm_sub,
    bm_sub_chains,
)
from checks.numerics import ftz


def host_bm_sum_fold(var part: List[Float32], leaves: Int, cells: Int, divisor: Int) -> List[Float32]:
    """`bm_sum_fold`: the binary-counter levels, then the remainders right
    to left, then `/ divisor` when `divisor > 0`."""
    var rem = List[Float32](length=BM_MAX_LEVELS * max(cells, 1), fill=Float32(0.0))
    var count = leaves
    var level = 0
    var mask = 0
    while count > 0:
        var half = count // 2
        var nxt = List[Float32](length=max(1, half) * max(cells, 1), fill=Float32(0.0))
        for p in range((count + 1) // 2):
            for c in range(cells):
                if 2 * p + 1 < count:
                    nxt[p * cells + c] = bm_add(part[2 * p * cells + c], part[(2 * p + 1) * cells + c])
                else:
                    rem[level * cells + c] = part[2 * p * cells + c]
        if count % 2 == 1:
            mask |= 1 << level
        part = nxt^
        count = half
        level += 1
    var out = List[Float32](length=cells, fill=Float32(0.0))
    for c in range(cells):
        var acc = Float32(0.0)
        var have = False
        for lv in range(BM_MAX_LEVELS):
            if (mask >> lv) & 1 != 0:
                var r = rem[lv * cells + c]
                acc = bm_add(r, acc) if have else r
                have = True
        if divisor > 0:
            acc = bm_div(acc, Float32(divisor))
        out[c] = acc
    return out^


def host_bm_column_mean(x: List[Float32], n: Int, d: Int) -> List[Float32]:
    """`bm_column_mean`."""
    var leaf = bm_mean_leaf_rows(n)
    var leaves = bm_leaf_count(n, leaf)
    var part = List[Float32](length=max(1, leaves * d), fill=Float32(0.0))
    for k in range(leaves):
        var r0 = k * leaf
        var r1 = min(n, r0 + leaf)
        if d <= BM_TPB:
            var chains = bm_sub_chains(d)
            for j in range(d):
                var tot = Float32(0.0)
                for s in range(chains):
                    var acc = Float32(0.0)
                    var r = r0 + s
                    while r < r1:
                        acc = bm_add(acc, x[r * d + j])
                        r += chains
                    tot = acc if s == 0 else bm_add(tot, acc)
                part[k * d + j] = tot
        else:
            for j in range(d):
                var acc = Float32(0.0)
                for r in range(r0, r1):
                    acc = bm_add(acc, x[r * d + j])
                part[k * d + j] = acc
    return host_bm_sum_fold(part^, leaves, d, n)


# Tried 2026-10-08 (MOJOLEARN_CLASSICAL_PCA_COV=23, the C23 one-pass Chan covariance arm, run ge123e6f9): NV/AMD pca
# istella 2.28x/1.27x SLOWER, taxi 0.90x/0.78x faster (dimension-dependent; combined 1.195x SLOWER) -> deleted
# (c04 deleted 2026-10-10, lane/grid-act-6). Recoverable at main 42d1e42c6; row in docs/apple-fast/EXPERIMENTS.md.


# TOMBSTONE: MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS (slower) deleted 2026-10-10 by lane/grid-act-6; code recoverable at 328b0ae58.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_TSVD_FUSED_STATS.patch; record in docs/TOMBSTONES.md.
