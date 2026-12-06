# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Cox elastic-net path on the GPU column (lane NEW-BIOMED, 2026-12-06): survival/cox_path.mojo's path over the
shared device steps (survival/survival_device.mojo `DeviceCoxSteps`, built once for the whole path), so every Newton
step of every alpha is the Cox fit's device step and its words equal the host column's.

The preparation is the device fit's own opening (survival/survival_device.mojo `cox_fit_device`: one upload of the
admitted words, the moments by `dev_colsum` and `k_cox_moment` / `k_cox_square`, the moments down once for the
constant-column check), then `DeviceCoxSteps`; the path's driver loop and the grid are survival/cox_path.mojo's.
THE HOST, per path: the p x p Newton algebra of each iteration (the device fit's documented host step), the grid
(n_alphas words) and the outputs (r x p words). No host loop over rows.
"""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from survival.common import F64P
from survival.scan import chunk_count
from survival.run import CoxFitRequest, check_moments
from survival.survival_device import (
    Scratch, Sorter, DeviceCoxSteps, dev_colsum, k_cox_moment, k_cox_square, SURV_TPB, SURV_DEVCTX_SLOT,
    surv_up_w, surv_up_i, surv_new_w, surv_down_w,
)
from survival.cox_path import (
    CoxPath, CoxPathSpec, cox_path_grid, cox_path_run, cox_path_scale, cox_null_loglik_positions,
)


def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


def cox_path_device(x: Int, t: Int, e: Int, w: Int, codes: Int, has_strata: Bool, k: Int, entry: Int,
                    has_entry: Bool, n: Int, p: Int, factor: List[Float64], given: List[Float64],
                    spec: CoxPathSpec, plain: Bool) raises -> CoxPath:
    """survival/cox_path.mojo `cox_path_host` on the device (module note). The addresses are the admitted float64
    (and int32 codes) words of the call. The path's scale (survival/cox_path.mojo `cox_path_scale`, p host words
    from the downloaded standard deviations) is uploaded once and takes the standard deviations' place in the
    shared device steps, as `cox_path_host` passes it to `cox_prepare`."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var r = CoxFitRequest()
    r.n = n
    r.p = p
    r.k = k
    r.has_strata = has_strata
    r.ties = spec.ties
    r.x = x
    r.t = t
    r.e = e
    r.w = w
    r.codes = codes
    r.has_entry = has_entry
    r.entry = entry
    var xd = surv_up_w(ctx, x, n * p)
    var td = surv_up_w(ctx, t, n)
    var ed = surv_up_w(ctx, e, n)
    var wd = surv_up_w(ctx, w, n)
    var cd = surv_up_i(ctx, codes, n if has_strata else 1)
    var nd = surv_up_w(ctx, entry, n if has_entry else 1)
    var scratch = Scratch(ctx, chunk_count(n) * p, chunk_count(n))
    var mean = surv_new_w(ctx, p)
    var std = surv_new_w(ctx, p)
    dev_colsum(ctx, xd.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p,
               mean.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    ctx.enqueue_function[k_cox_moment](
        mean.unsafe_ptr(), Int32(p), Int32(n), Int32(0), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var dev = surv_new_w(ctx, n * p)
    ctx.enqueue_function[k_cox_square](
        xd.unsafe_ptr(), mean.unsafe_ptr(), dev.unsafe_ptr(), Int32(n), Int32(p),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    dev_colsum(ctx, dev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p,
               std.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    ctx.enqueue_function[k_cox_moment](
        std.unsafe_ptr(), Int32(p), Int32(n), Int32(1), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var std_h = List[Float64](length=max(p, 1), fill=0.0)
    surv_down_w(ctx, std, p, Int(std_h.unsafe_ptr()))
    _ = dev^
    _ = scratch^
    check_moments(F64P(unsafe_from_address=Int(std_h.unsafe_ptr())), p)
    var scale_h = cox_path_scale(std_h, n, p, spec.normalize)
    var scale = surv_up_w(ctx, Int(scale_h.unsafe_ptr()), p)
    var sorter = Sorter(ctx, n)
    var steps = DeviceCoxSteps(ctx, r, mean, scale, xd, td, ed, wd, cd, nd, sorter)
    var alphas = given.copy()
    if len(alphas) == 0:
        var zero = List[Float64](length=max(p, 1), fill=0.0)
        var grad0 = steps.evaluate(zero, spec.ties).grad.copy()
        alphas = cox_path_grid(grad0, n, p, factor, spec)
    var ll_null = cox_null_loglik_positions(F64P(unsafe_from_address=t), F64P(unsafe_from_address=e), n) if plain else 0.0
    var path = cox_path_run(steps, n, p, scale_h, factor, alphas, spec, ll_null, plain)
    _ = steps^
    _ = scale^
    _ = sorter^
    _ = xd^
    _ = td^
    _ = ed^
    _ = wd^
    _ = cd^
    _ = nd^
    _ = mean^
    _ = std^
    return path^
