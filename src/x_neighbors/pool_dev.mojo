# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of `pool_cols` (lane w735; `pool_items.mojo` says what it computes): one thread per output cell on
the x_neighbors stream. `src` may be a model-selection fold's slot (a negative word, core/fold_x_device.mojo: `_buf`)."""
from max.gpu.host import DeviceContext
from x_neighbors.device_ops import xn_ctx, _buf, _buf_i, _down, _grid, _tid, BLOCK
from x_neighbors.items import FP, IP
from x_neighbors.pool_items import POOL_MEAN, POOL_MEDIAN, POOL_MAX, POOL_MIN, pool_cols_item, pool_cols_check


def pool_cols_kernel[FUNC: Int](src: FP, order: IP, starts: IP, res: FP, cells_: Int64, d_: Int64, k_: Int64):
    var t = _tid()
    if t < Int(cells_):
        pool_cols_item[FUNC](t, src, order, starts, res, Int(d_), Int(k_))


def _pool_run[FUNC: Int](src: Int, order: Int, starts: Int, res: Int, n: Int, d: Int, k: Int) raises:
    var ctx = xn_ctx()
    var d_src = _buf(ctx, src, n * d, True)
    var d_order = _buf_i(ctx, order, d, True)
    var d_starts = _buf_i(ctx, starts, k + 1, True)
    var d_res = _buf(ctx, res, n * k, False)
    ctx.enqueue_function[pool_cols_kernel[FUNC]](
        d_src.unsafe_ptr(), d_order.unsafe_ptr(), d_starts.unsafe_ptr(), d_res.unsafe_ptr(), Int64(n * k), Int64(d),
        Int64(k), grid_dim=_grid(n * k), block_dim=(BLOCK if n * k > 1 else 1),
    )
    _down(ctx, d_res, res, n * k)
    ctx.synchronize()
    _ = d_src^
    _ = d_order^
    _ = d_starts^
    _ = d_res^
    _ = ctx^


def op_pool_cols(src: Int, order: Int, starts: Int, res: Int, n: Int, d: Int, k: Int, func: Int) raises:
    """The device column of `pool_host.op_pool_cols`."""
    pool_cols_check(n, d, k, func)
    if func == POOL_MEAN:
        _pool_run[POOL_MEAN](src, order, starts, res, n, d, k)
    elif func == POOL_MEDIAN:
        _pool_run[POOL_MEDIAN](src, order, starts, res, n, d, k)
    elif func == POOL_MAX:
        _pool_run[POOL_MAX](src, order, starts, res, n, d, k)
    else:
        _pool_run[POOL_MIN](src, order, starts, res, n, d, k)
