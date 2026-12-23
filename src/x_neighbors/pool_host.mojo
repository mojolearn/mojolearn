# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of `pool_cols` (lane w735; `pool_items.mojo` says what it computes): the device threads' items split
over the host's cores."""
from core.host_column import host_items
from x_neighbors.host_ops import X_NEIGHBORS_HOST_SABOTAGE
from x_neighbors.items import FP, IP
from x_neighbors.pool_items import POOL_MEAN, POOL_MEDIAN, POOL_MAX, POOL_MIN, pool_cols_item, pool_cols_check


def _pool_run[FUNC: Int](src: Int, order: Int, starts: Int, res: Int, n: Int, d: Int, k: Int, work: Int):
    var p_src = FP(unsafe_from_address=src)
    var p_order = IP(unsafe_from_address=order)
    var p_starts = IP(unsafe_from_address=starts)
    var p_res = FP(unsafe_from_address=res)

    def _item(t: Int) {imm p_src, imm p_order, imm p_starts, imm p_res, imm d, imm k}:
        pool_cols_item[FUNC](t, p_src, p_order, p_starts, p_res, d, k)

    host_items(_item, n * k, work)


def op_pool_cols(src: Int, order: Int, starts: Int, res: Int, n: Int, d: Int, k: Int, func: Int) raises:
    """res (n x k) = the statistic `func` of src's (n x d) grouped columns (`pool_items.mojo`)."""
    pool_cols_check(n, d, k, func)
    if func == POOL_MEAN:
        _pool_run[POOL_MEAN](src, order, starts, res, n, d, k, n * d)
    elif func == POOL_MEDIAN:
        _pool_run[POOL_MEDIAN](src, order, starts, res, n, d, k, 32 * n * d)
    elif func == POOL_MAX:
        _pool_run[POOL_MAX](src, order, starts, res, n, d, k, n * d)
    else:
        _pool_run[POOL_MIN](src, order, starts, res, n, d, k, n * d)
    comptime if X_NEIGHBORS_HOST_SABOTAGE:
        if n > 0:
            var moved = FP(unsafe_from_address=res)
            moved.unsafe_store(0, moved.unsafe_load(0) + Float32(1e-3))
