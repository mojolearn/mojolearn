# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from core.science_ctx_slots import SURVIVAL_FN_CTX_SLOT
from survival.common import F64P
from survival.scan import chunk_count
from survival.run import CoxFitRequest, check_moments
from survival.survival_device import (
    Scratch, Sorter, DeviceCoxSteps, dev_colsum, k_cox_moment, k_cox_square, SURV_TPB,
    surv_up_w, _in_w, surv_up_i, surv_new_w, surv_down_w, k_fill_w, strata_codes_on,
)
from survival.cox_path import (
    CoxPath, CoxPathSpec, cox_path_refuse_rows, cox_path_steps, cox_path_scale, cox_null_loglik_positions,
)
from core.launch_words import launch_tid as _tid
from core.transfer import transfer_download_list
from survival.w64 import IP32, WP64, W_ONE, W_ZERO, weq, wint, wlog, wlt, wneg

#: a float64 word's magnitude bits, and +infinity's word
comptime _SIZE = UInt64(0x7FFFFFFFFFFFFFFF)
comptime _INFINITY = UInt64(0x7FF0000000000000)


def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


def cox_path_device(x: Int, t: Int, e: Int, w: Int, codes: Int, has_strata: Bool, k: Int, entry: Int,
                    has_entry: Bool, n: Int, p: Int, factor: List[Float64], given: List[Float64],
                    spec: CoxPathSpec, plain: Bool) raises -> CoxPath:
    """survival/cox_path.mojo `cox_path_host` on the device (module note). The addresses are the admitted float64
    (and int32 codes) words of the call. The path's scale (survival/cox_path.mojo `cox_path_scale`, p host words
    from the downloaded standard deviations) is uploaded once and takes the standard deviations' place in the
    shared device steps, as `cox_path_host` passes it to `cox_prepare`."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var xd = surv_up_w(ctx, x, n * p)
    var td = surv_up_w(ctx, t, n)
    var ed = surv_up_w(ctx, e, n)
    var wd = surv_up_w(ctx, w, n)
    var cd = surv_up_i(ctx, codes, n if has_strata else 1)
    var nd = surv_up_w(ctx, entry, n if has_entry else 1)
    var ll_null = cox_null_loglik_positions(F64P(unsafe_from_address=t), F64P(unsafe_from_address=e), n) if plain else 0.0
    var path = _path_on(ctx, xd, td, ed, wd, cd, nd, has_strata, k, has_entry, n, p, factor, given, spec, ll_null, plain)
    _ = xd^
    _ = td^
    _ = ed^
    _ = wd^
    _ = cd^
    _ = nd^
    return path^


#: `cox_path_lent`'s `there` bits: the request's address slot (survival/cox_path_entry.mojo) of a lent input
comptime PATH_X = 1 << 0
comptime PATH_T = 1 << 1
comptime PATH_E = 1 << 2
comptime PATH_W = 1 << 3
comptime PATH_STRATA = 1 << 4
comptime PATH_ENTRY = 1 << 5


def k_path_rows(t: WP64, e: WP64, w: WP64, entry: WP64, has_entry: Int32, n: Int32, bad: IP32):
    """One row a thread: survival/cox_path_entry.mojo's refusals of a row, 1 in the refusal's own word: an event that is
    neither 0 nor 1, a weight that is not above 0, an entry at or after the duration (a NaN of either compares false)."""
    var i = _tid()
    if i >= Int(n):
        return
    var event = e[unsafe_offset=i]
    if not weq(event, W_ZERO) and not weq(event, W_ONE):
        bad[unsafe_offset=0] = Int32(1)
    var weight = w[unsafe_offset=i]
    if weight == 0 or weight > _INFINITY:  # (0; a negative number, a NaN)
        bad[unsafe_offset=1] = Int32(1)
    if has_entry != 0:
        var a = entry[unsafe_offset=i]
        var b = t[unsafe_offset=i]
        if (a & _SIZE) <= _INFINITY and (b & _SIZE) <= _INFINITY and not wlt(a, b):
            bad[unsafe_offset=2] = Int32(1)


def k_path_null(order: IP32, e: WP64, terms: WP64, n: Int32):
    """One sorted position a thread: its term of survival/cox_path.mojo `cox_null_loglik_positions`."""
    var r = _tid()
    if r < Int(n):
        terms[unsafe_offset=r] = (wneg(wlog(wint(r + 1)))
                                  if not weq(e[unsafe_offset=Int(order[unsafe_offset=r])], W_ZERO) else W_ZERO)


def _null_loglik_on(ctx: DeviceContext, mut td: DeviceBuffer[DType.uint64], mut ed: DeviceBuffer[DType.uint64],
                    n: Int) raises -> Float64:
    """survival/cox_path.mojo `cox_null_loglik_positions` over rows that lie on the device: the same stable order, terms and
    fixed-order sum; the one number home."""
    var sorter = Sorter(ctx, n)
    sorter.by_words(ctx, td.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
    var terms = surv_new_w(ctx, n)
    ctx.enqueue_function[k_path_null](
        sorter.order(), ed.unsafe_ptr(), terms.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
        block_dim=(SURV_TPB, 1, 1),
    )
    var scratch = Scratch(ctx, chunk_count(n), chunk_count(n))
    var total = surv_new_w(ctx, 1)
    dev_colsum(ctx, terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, 1,
               total.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    var home = List[Float64](length=1, fill=0.0)
    surv_down_w(ctx, total, 1, Int(home.unsafe_ptr()))  # (waits)
    _ = sorter^
    _ = terms^
    _ = scratch^
    _ = total^
    return home[0]


def _given_or_ones(ctx: DeviceContext, address: Int, n: Int, there: Int) raises -> DeviceBuffer[DType.uint64]:
    """A column of the call, or ones where it was not given."""
    if address != 0:
        return _in_w(ctx, address, n, there)
    var ones = surv_new_w(ctx, n)
    ctx.enqueue_function[k_fill_w](
        ones.unsafe_ptr(), Int32(n), W_ONE, grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    return ones^


def cox_path_lent(x: Int, t: Int, e: Int, w: Int, strata: Int, entry: Int, n: Int, p: Int, factor: List[Float64],
                  given: List[Float64], spec: CoxPathSpec, there: Int) raises -> CoxPath:
    """The path of a call lent some of its rows on the device (`there`: PATH_*; an address 0 is an array not given): each
    row's refusal, the strata's codes and the null log-likelihood are made there, and no row comes home."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var xd = _in_w(ctx, x, n * p, there & PATH_X)
    var td = _in_w(ctx, t, n, there & PATH_T)
    var ed = _given_or_ones(ctx, e, n, there & PATH_E)
    var wd = _given_or_ones(ctx, w, n, there & PATH_W)
    var has_entry = entry != 0
    var nd = _in_w(ctx, entry, n, there & PATH_ENTRY) if has_entry else surv_new_w(ctx, 1)
    var bad = ctx.enqueue_create_buffer[DType.int32](3)
    ctx.enqueue_memset(bad, Int32(0))
    ctx.enqueue_function[k_path_rows](
        td.unsafe_ptr(), ed.unsafe_ptr(), wd.unsafe_ptr(), nd.unsafe_ptr(), Int32(1) if has_entry else Int32(0), Int32(n),
        bad.unsafe_ptr(), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var found = transfer_download_list[DType.int32](ctx, bad, 3)
    _ = bad^
    cox_path_refuse_rows(found[0] != 0, found[1] != 0, found[2] != 0)
    var cd = ctx.enqueue_create_buffer[DType.int32](n if strata != 0 else 1)
    var k = 1
    if strata != 0:
        var ld = _in_w(ctx, strata, n, there & PATH_STRATA)
        var sorter = Sorter(ctx, n)
        k = strata_codes_on(ctx, ld, n, sorter, cd)  # (waits)
        _ = ld^
        _ = sorter^
    var plain = w == 0 and strata == 0 and entry == 0
    var ll_null = _null_loglik_on(ctx, td, ed, n) if plain else 0.0
    var path = _path_on(ctx, xd, td, ed, wd, cd, nd, k > 1, k, has_entry, n, p, factor, given, spec, ll_null, plain)
    _ = xd^
    _ = td^
    _ = ed^
    _ = wd^
    _ = cd^
    _ = nd^
    return path^


def _path_on(ctx: DeviceContext, mut xd: DeviceBuffer[DType.uint64], mut td: DeviceBuffer[DType.uint64],
             mut ed: DeviceBuffer[DType.uint64], mut wd: DeviceBuffer[DType.uint64], mut cd: DeviceBuffer[DType.int32],
             mut nd: DeviceBuffer[DType.uint64], has_strata: Bool, k: Int, has_entry: Bool, n: Int, p: Int,
             factor: List[Float64], given: List[Float64], spec: CoxPathSpec, ll_null: Float64,
             plain: Bool) raises -> CoxPath:
    """The path over the admitted rows on the device: the one body of `cox_path_device` and `cox_path_lent`. `ll_null` the
    null log-likelihood of a `plain` call (no weights, strata or entry)."""
    var r = CoxFitRequest()
    r.n = n
    r.p = p
    r.k = k
    r.has_strata = has_strata
    r.ties = spec.ties
    r.has_entry = has_entry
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
    var path = cox_path_steps(steps, n, p, scale_h, factor, given, spec, ll_null, plain)
    _ = steps^
    _ = scale^
    _ = sorter^
    _ = mean^
    _ = std^
    return path^
