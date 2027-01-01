# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column of the Monte Carlo pricing and risk family (lane nf-montecarlo, 2026-12-01): the inputs are uploaded
once, every unit runs on the device (one thread per option, path, scenario or sample; mcrisk/kernels.mojo), and the
results come back in one synchronize per call. THE HOST, per call: the driver loops over model structure only (the
tree's levels, the selection's four passes, the exercise dates of a least-squares Monte Carlo fit), each tagged
`# driver-loop`. No host loop over paths, rows or a downloaded buffer.

AN ARRAY THAT STAYS ON THE DEVICE (lane w913): the request's last word of the closed forms, the implied volatility, the
risk measures and the stress P&L says which addresses are device memory (mcrisk/api.mojo): such an input is read where it
lies and such an answer is written, and published, where it stays (core/device_lent.mojo).

No module state: the context is the process's (core/neural_context.mojo), on the session's queue."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import answer_land, answer_words, device_view, lent_words
from core.fold_x_device import fold_x_view
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.science_ctx_slots import MCRISK_CTX_SLOT
from core.session_queue import on_session_queue
from mcrisk.arith import FPtr, IPtr, UPtr, LPtr
from mcrisk.dispatch import mc_word, mc_real, mc_f32, mc_fptr
from mcrisk.reduce import (
    tree_rows_next, tree_scratch_words, tree_region_b, select_chunks, MC_SELECT_BINS,
)
from mcrisk.kernels import (
    mc_bs_kernel, mc_iv_kernel, mc_tree_kernel, mc_select_init_kernel, mc_select_hist_kernel,
    mc_select_merge_kernel, mc_select_pick_kernel, mc_select_tail_kernel, mc_copy_kernel, mc_sde_kernel,
    mc_sde_settings_kernel, mc_sde_there_kernel,
    mc_price_kernel, mc_lsm_path_kernel, mc_lsm_basis_kernel, mc_lsm_solve_kernel, mc_lsm_decide_kernel,
    mc_lsm_final_kernel, mc_risk_finish_kernel, mc_scenario_kernel, mc_stress_kernel, mc_cop_rvs_kernel,
    mc_cop_density_kernel, mc_kt_count_kernel, mc_kt_chunk_kernel, mc_kt_total_kernel,
    mc_km_block_kernel, mc_km_load_kernel, mc_km_merge_kernel, mc_km_ties_kernel, mc_km_total_kernel,
)
from mcrisk.risk import mcvar_prepare
from mcrisk.kendall_merge import KM_BLOCK, KM_SUMS, KM_TIES_A, KM_TIES_B, KM_TIES_BOTH, MCRISK_KENDALL_MERGED, km_chunks, km_counted
from mcrisk.copula import (
    COP_FIT, COP_RVS, COP_T, KT_WORDS, kt_chunks, cop_param_words, copula_prepare, copula_fit_finish,
)
from mcrisk.dispatch import mc_seed
from mcrisk.api import MC_SDE_LENT
from mcrisk.paths import SDE_SETTINGS, SDE_WORDS, sde_dims
from mcrisk.pricing import lsm_disc_table, LSM_COLS, LSM_BETA_WORDS
from mcrisk.requests import sde_request, price_request, american_request
from mcrisk.requests import MC_SDE_THERE  # lane w1278
from mcrisk.publish import price_publish, american_publish

#: Threads per block of every launch. A unit carries a handful of float32 scalars in registers (a path's state, an
#: option's core); 128 keeps occupancy on the register-heavier units (the root finder, the Heston step) on every
#: vendor (cost reasoning, not a measured shape).
comptime MC_TPB = 128


@always_inline
def mc_grid(units: Int) -> Int:
    return (units + MC_TPB - 1) // MC_TPB if units > 0 else 1


def mcrisk_ctx() raises -> DeviceContext:
    """The family's one process-lifetime context: the session's (core/session_queue.mojo)."""
    comptime assert on_session_queue(MCRISK_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    return process_ctx[MCRISK_CTX_SLOT]()


@always_inline
def _lent(word: Int, slot: Int) -> Bool:
    """Whether address `slot` of a request is device memory, by its lent word."""
    return (word >> slot) & 1 != 0


def _option_words(ctx: DeviceContext, aa: Int, pp: Int, slot: Int) raises -> DeviceBuffer[DType.float32]:
    """Option input `slot` of MC_BS / MC_IV on the device: one word for a broadcast input, else one an option; the lent
    words themselves where the request says so."""
    return lent_words[DType.float32](ctx, mc_word(aa, slot), _len(mc_word(pp, 0), mc_word(pp, 2 + slot)),
                                     _lent(mc_word(pp, 9), slot))


def mc_up_f(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` host words in a new device buffer; below 0 `address` is the word of a hand-off slot, whose words are read
    where they lie (the slots live on this context, the session's)."""
    if address < 0:
        return fold_x_view(address, count)
    var buf = ctx.enqueue_create_buffer[DType.float32](count if count > 0 else 1)
    if count > 0:
        ctx.enqueue_copy(dst_buf=buf, src_ptr=mc_fptr(address))
    return buf^


@always_inline
def _len(n: Int, stride: Int) -> Int:
    return n if stride == 1 else 1


@always_inline
def _fp(mut buf: DeviceBuffer[DType.float32]) -> FPtr:
    """A device buffer's words as the bodies' pointer type (the survival family's spelling)."""
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _ip(mut buf: DeviceBuffer[DType.int32]) -> IPtr:
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _up(mut buf: DeviceBuffer[DType.uint32]) -> UPtr:
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


# ---------------------------------------------------------------- the reductions (shared by the operations below)
def mc_tree_device(ctx: DeviceContext, src: FPtr, rows: Int, cols: Int, scratch: FPtr) raises -> Int:
    """The fixed-order tree sum of a (rows, cols) device block into `scratch` (tree_scratch_words(rows, cols) words);
    answers the word offset of the one result row in `scratch`. The launches are queued on `ctx`; the caller
    synchronizes."""
    var r = rows
    var b_at = tree_region_b(rows, cols)
    var units = tree_rows_next(r) * cols
    ctx.enqueue_function[mc_tree_kernel](src, scratch, Int32(1), Int32(0), Int32(0), Int32(r), Int32(cols),
                                         Int32(units), grid_dim=mc_grid(units), block_dim=MC_TPB)
    r = tree_rows_next(r)
    var at = 0
    while r > 1:  # driver-loop: over the tree's levels, ceil(log2 rows) of them
        units = tree_rows_next(r) * cols
        var to = b_at if at == 0 else 0
        ctx.enqueue_function[mc_tree_kernel](src, scratch, Int32(0), Int32(at), Int32(to), Int32(r), Int32(cols),
                                             Int32(units), grid_dim=mc_grid(units), block_dim=MC_TPB)
        at = to
        r = tree_rows_next(r)
    return at


def mc_select_device(ctx: DeviceContext, x: FPtr, rows: Int, cols: Int, k: Int, state: UPtr, less: IPtr,
                     kk: IPtr) raises:
    """The k-th smallest key of every column of a (rows, cols) device block into `state` (2 cols words: the key,
    then its full mask) and the count strictly below it into `less` (cols words). Queued on `ctx`."""
    var chunks = select_chunks(rows)
    var hist = ctx.enqueue_create_buffer[DType.int32](cols * chunks * MC_SELECT_BINS)
    var total = ctx.enqueue_create_buffer[DType.int32](cols * MC_SELECT_BINS)
    ctx.enqueue_function[mc_select_init_kernel](state, less, kk, Int32(k), Int32(cols), grid_dim=mc_grid(cols),
                                                block_dim=MC_TPB)
    for p in range(4):  # driver-loop: over the selection's four 8-bit passes, most significant first
        var shift = 24 - 8 * p
        var hu = cols * chunks
        ctx.enqueue_function[mc_select_hist_kernel](x, Int32(rows), Int32(cols), state, hist.unsafe_ptr(),
                                                    Int32(shift), Int32(hu), grid_dim=mc_grid(hu), block_dim=MC_TPB)
        var mu = cols * MC_SELECT_BINS
        ctx.enqueue_function[mc_select_merge_kernel](hist.unsafe_ptr(), Int32(rows), total.unsafe_ptr(), Int32(mu),
                                                     grid_dim=mc_grid(mu), block_dim=MC_TPB)
        ctx.enqueue_function[mc_select_pick_kernel](total.unsafe_ptr(), state, less, kk, Int32(shift), Int32(cols),
                                                    grid_dim=mc_grid(cols), block_dim=MC_TPB)
    ctx.synchronize()
    _ = hist^
    _ = total^


# ---------------------------------------------------------------- black_scholes and the Greeks
def mcrisk_bs_device(aa: Int, pp: Int) raises:
    var n = mc_word(pp, 0)
    var ctx = mcrisk_ctx()
    var d_s = _option_words(ctx, aa, pp, 0)
    var d_k = _option_words(ctx, aa, pp, 1)
    var d_t = _option_words(ctx, aa, pp, 2)
    var d_r = _option_words(ctx, aa, pp, 3)
    var d_v = _option_words(ctx, aa, pp, 4)
    var d_q = _option_words(ctx, aa, pp, 5)
    var d_c = _option_words(ctx, aa, pp, 6)
    var there = _lent(mc_word(pp, 9), 7)
    var d_dst = answer_words[DType.float32](ctx, mc_word(aa, 7), n, there)
    ctx.enqueue_function[mc_bs_kernel](
        d_s.unsafe_ptr(), d_k.unsafe_ptr(), d_t.unsafe_ptr(), d_r.unsafe_ptr(), d_v.unsafe_ptr(), d_q.unsafe_ptr(),
        d_c.unsafe_ptr(), d_dst.unsafe_ptr(), Int32(n), Int32(mc_word(pp, 1)), Int32(mc_word(pp, 2)),
        Int32(mc_word(pp, 3)), Int32(mc_word(pp, 4)), Int32(mc_word(pp, 5)), Int32(mc_word(pp, 6)),
        Int32(mc_word(pp, 7)), Int32(mc_word(pp, 8)), grid_dim=mc_grid(n), block_dim=MC_TPB,
    )
    answer_land(ctx, d_dst, mc_word(aa, 7), n, there, MEMBER_F32)
    ctx.synchronize()
    _ = d_s^
    _ = d_k^
    _ = d_t^
    _ = d_r^
    _ = d_v^
    _ = d_q^
    _ = d_c^
    _ = d_dst^


# ---------------------------------------------------------------- implied_volatility
def mcrisk_iv_device(aa: Int, pp: Int, ff: Int) raises:
    var n = mc_word(pp, 0)
    var ctx = mcrisk_ctx()
    var d_p = _option_words(ctx, aa, pp, 0)
    var d_s = _option_words(ctx, aa, pp, 1)
    var d_k = _option_words(ctx, aa, pp, 2)
    var d_t = _option_words(ctx, aa, pp, 3)
    var d_r = _option_words(ctx, aa, pp, 4)
    var d_q = _option_words(ctx, aa, pp, 5)
    var d_c = _option_words(ctx, aa, pp, 6)
    var there = _lent(mc_word(pp, 9), 7)
    var d_dst = answer_words[DType.float32](ctx, mc_word(aa, 7), n, there)
    var d_st = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[mc_iv_kernel](
        d_p.unsafe_ptr(), d_s.unsafe_ptr(), d_k.unsafe_ptr(), d_t.unsafe_ptr(), d_r.unsafe_ptr(), d_q.unsafe_ptr(),
        d_c.unsafe_ptr(), d_dst.unsafe_ptr(), d_st.unsafe_ptr(), mc_f32(ff, 0), Int32(mc_word(pp, 1)), Int32(n),
        Int32(mc_word(pp, 2)), Int32(mc_word(pp, 3)), Int32(mc_word(pp, 4)), Int32(mc_word(pp, 5)),
        Int32(mc_word(pp, 6)), Int32(mc_word(pp, 7)), Int32(mc_word(pp, 8)), grid_dim=mc_grid(n), block_dim=MC_TPB,
    )
    # (lane w913: the status words stay on the device; nobody read the copy that was downloaded here, a NaN says it)
    answer_land(ctx, d_dst, mc_word(aa, 7), n, there, MEMBER_F32)
    ctx.synchronize()
    _ = d_p^
    _ = d_s^
    _ = d_k^
    _ = d_t^
    _ = d_r^
    _ = d_q^
    _ = d_c^
    _ = d_dst^
    _ = d_st^


def _download_row(ctx: DeviceContext, scratch: FPtr, at: Int, count: Int) raises -> List[Float32]:
    """The `count` words of a tree's result row (at `at` in the scratch block), through one small device buffer."""
    var small = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_function[mc_copy_kernel](scratch, Int32(at), small.unsafe_ptr(), Int32(count), grid_dim=1,
                                         block_dim=MC_TPB)
    var words = List[Float32](length=count, fill=Float32(0))
    ctx.enqueue_copy(dst_ptr=mc_fptr(Int(words.unsafe_ptr())), src_buf=small)
    ctx.synchronize()
    _ = small^
    return words^


# ---------------------------------------------------------------- SDE paths
def mcrisk_sde_device(aa: Int, pp: Int, ff: Int) raises:
    var prm = sde_request(pp, ff)
    var n_paths = mc_word(pp, 2)
    var words = n_paths * (prm.n_steps + 1) * sde_dims(prm.model)
    var seed = mc_seed(pp, 4)
    var ctx = mcrisk_ctx()
    # lane w1278: for a caller that keeps the paths on the device (MC_SDE_THERE) the kernel writes them into the
    # answer's own words and nothing comes home; else into a buffer of the run's, downloaded once, as it was
    var there = (mc_word(pp, 0) & MC_SDE_THERE) != 0
    var d_dst = answer_words[DType.float32](ctx, mc_word(aa, 0), words, there)
    if (mc_word(pp, 0) & MC_SDE_LENT) != 0:
        # lane w1327: the settings that lie on the device take their places among the host's, on one queue; one thread
        # makes the run's constants of them, and the paths' launch reads both there
        var home = List[Float32](length=SDE_WORDS, fill=Float32(0))
        for k in range(SDE_SETTINGS):  # small-loop(the nine settings)
            home[k] = mc_f32(ff, k)
        var d_set = mc_up_f(ctx, Int(home.unsafe_ptr()), SDE_WORDS)
        var parts = List[DeviceBuffer[DType.float32]]()
        for k in range(SDE_SETTINGS):  # small-loop(the nine settings)
            if mc_word(aa, 1 + k) != 0:
                var place = d_set.create_sub_buffer[DType.float32](k, 1)
                var value = device_view[DType.float32](ctx, mc_word(aa, 1 + k), 1)
                ctx.enqueue_copy(dst_buf=place, src_buf=value)
                parts.append(place^)
                parts.append(value^)
        ctx.enqueue_function[mc_sde_settings_kernel](
            d_set.unsafe_ptr(), Int32(prm.model), Int32(prm.method), Int32(prm.n_steps),
            Int32(1 if mc_word(aa, SDE_SETTINGS) != 0 else 0), grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[mc_sde_there_kernel](
            d_dst.unsafe_ptr(), d_set.unsafe_ptr(), Int32(prm.model), Int32(prm.method), Int32(prm.n_steps), seed.lo,
            seed.hi, Int32(n_paths), grid_dim=mc_grid(n_paths), block_dim=MC_TPB,
        )
        answer_land(ctx, d_dst, mc_word(aa, 0), words, there, MEMBER_F32)
        ctx.synchronize()
        _ = len(home)  # read by the upload, which the wait ended
        _ = parts^
        _ = d_set^
        _ = d_dst^
        return
    ctx.enqueue_function[mc_sde_kernel](
        d_dst.unsafe_ptr(), Int32(prm.model), Int32(prm.method), Int32(prm.n_steps), prm.x0, prm.v0, prm.mu,
        prm.sigma, prm.kappa, prm.theta, prm.xi, prm.rho, prm.dt, prm.sqdt, prm.rho_c, prm.drift_x, prm.vol_x,
        prm.half_s2dt, prm.decay, prm.ou_sd, seed.lo, seed.hi, Int32(n_paths), grid_dim=mc_grid(n_paths),
        block_dim=MC_TPB,
    )
    answer_land(ctx, d_dst, mc_word(aa, 0), words, there, MEMBER_F32)
    ctx.synchronize()
    _ = d_dst^


# ---------------------------------------------------------------- Monte Carlo prices
def mcrisk_price_device(aa: Int, pp: Int, ff: Int) raises:
    var prm = price_request(pp, ff)
    var n_paths = mc_word(pp, 1)
    var units = n_paths // 2 if prm.antithetic else n_paths
    var seed = mc_seed(pp, 3)
    var ctx = mcrisk_ctx()
    var d_y = ctx.enqueue_create_buffer[DType.float32](units * 2)
    var d_scr = ctx.enqueue_create_buffer[DType.float32](tree_scratch_words(units, 2))
    ctx.enqueue_function[mc_price_kernel](
        d_y.unsafe_ptr(), Int32(prm.kind), Int32(prm.n_steps), Int32(1 if prm.antithetic else 0),
        Int32(prm.barrier_kind), prm.cp, prm.s0, prm.k, prm.drift_x, prm.vol_x, prm.disc, prm.barrier, prm.rebate,
        seed.lo, seed.hi, Int32(units), grid_dim=mc_grid(units), block_dim=MC_TPB,
    )
    var at = mc_tree_device(ctx, _fp(d_y), units, 2, _fp(d_scr))
    var sums = _download_row(ctx, _fp(d_scr), at, 2)
    _ = d_y^
    _ = d_scr^
    price_publish(mc_fptr(mc_word(aa, 0)), sums[0], sums[1], units)


# ---------------------------------------------------------------- American by least-squares Monte Carlo
def mcrisk_american_device(aa: Int, pp: Int, ff: Int) raises:
    var prm = american_request(pp, ff)
    var n_paths = mc_word(pp, 0)
    var steps = prm.n_steps
    var seed = mc_seed(pp, 2)
    var table = lsm_disc_table(mc_f32(ff, 4), mc_f32(ff, 3), steps)
    var ctx = mcrisk_ctx()
    var d_s = ctx.enqueue_create_buffer[DType.float32](n_paths * (steps + 1))
    var d_cash = ctx.enqueue_create_buffer[DType.float32](n_paths)
    var d_tau = ctx.enqueue_create_buffer[DType.int32](n_paths)
    var d_disc = ctx.enqueue_create_buffer[DType.float32](steps + 1)
    ctx.enqueue_copy(dst_buf=d_disc, src_ptr=mc_fptr(Int(table.unsafe_ptr())))
    var d_rows = ctx.enqueue_create_buffer[DType.float32](n_paths * LSM_COLS)
    var d_scr = ctx.enqueue_create_buffer[DType.float32](tree_scratch_words(n_paths, LSM_COLS))
    var d_beta = ctx.enqueue_create_buffer[DType.float32](LSM_BETA_WORDS)
    var anti = Int32(1 if prm.antithetic else 0)
    var units = n_paths // 2 if prm.antithetic else n_paths
    ctx.enqueue_function[mc_lsm_path_kernel](
        d_s.unsafe_ptr(), d_cash.unsafe_ptr(), d_tau.unsafe_ptr(), Int32(steps), anti, prm.cp, prm.s0, prm.k,
        prm.drift_x, prm.vol_x, seed.lo, seed.hi, Int32(units), grid_dim=mc_grid(units), block_dim=MC_TPB,
    )
    for back in range(1, steps):  # driver-loop: over the exercise dates, k = steps - 1 down to 1
        var k = steps - back
        ctx.enqueue_function[mc_lsm_basis_kernel](
            d_s.unsafe_ptr(), d_cash.unsafe_ptr(), d_tau.unsafe_ptr(), d_disc.unsafe_ptr(), d_rows.unsafe_ptr(),
            Int32(steps), prm.cp, prm.k, Int32(k), Int32(n_paths), grid_dim=mc_grid(n_paths), block_dim=MC_TPB,
        )
        var at = mc_tree_device(ctx, _fp(d_rows), n_paths, LSM_COLS, _fp(d_scr))
        ctx.enqueue_function[mc_lsm_solve_kernel](d_scr.unsafe_ptr(), Int32(at), d_beta.unsafe_ptr(), grid_dim=1,
                                                  block_dim=1)
        ctx.enqueue_function[mc_lsm_decide_kernel](
            d_s.unsafe_ptr(), d_cash.unsafe_ptr(), d_tau.unsafe_ptr(), d_beta.unsafe_ptr(), Int32(steps), prm.cp,
            prm.k, Int32(k), Int32(n_paths), grid_dim=mc_grid(n_paths), block_dim=MC_TPB,
        )
    var d_y = ctx.enqueue_create_buffer[DType.float32](units * 2)
    var d_scr2 = ctx.enqueue_create_buffer[DType.float32](tree_scratch_words(units, 2))
    ctx.enqueue_function[mc_lsm_final_kernel](d_cash.unsafe_ptr(), d_tau.unsafe_ptr(), d_disc.unsafe_ptr(),
                                              d_y.unsafe_ptr(), anti, Int32(units), grid_dim=mc_grid(units),
                                              block_dim=MC_TPB)
    var at2 = mc_tree_device(ctx, _fp(d_y), units, 2, _fp(d_scr2))
    var sums = _download_row(ctx, _fp(d_scr2), at2, 2)
    _ = len(table)
    _ = d_s^
    _ = d_cash^
    _ = d_tau^
    _ = d_disc^
    _ = d_rows^
    _ = d_scr^
    _ = d_beta^
    _ = d_y^
    _ = d_scr2^
    american_publish(mc_fptr(mc_word(aa, 0)), prm, sums[0], sums[1], units)


# ---------------------------------------------------------------- value at risk and expected shortfall
def _var_es_device(ctx: DeviceContext, x: FPtr, n: Int, m: Int, k: Int, var_dst: Int, es_dst: Int,
                   there: Bool) raises:
    """VaR and ES of every column of a (n, m) device block into the caller's words (mcrisk/risk.mojo), device words when
    `there`."""
    var d_state = ctx.enqueue_create_buffer[DType.uint32](2 * m)
    var d_less = ctx.enqueue_create_buffer[DType.int32](m)
    var d_kk = ctx.enqueue_create_buffer[DType.int32](m)
    mc_select_device(ctx, x, n, m, k, _up(d_state), _ip(d_less), _ip(d_kk))
    var d_tail = ctx.enqueue_create_buffer[DType.float32](n * m)
    ctx.enqueue_function[mc_select_tail_kernel](x, Int32(m), d_state.unsafe_ptr(), d_tail.unsafe_ptr(), Int32(n * m),
                                                grid_dim=mc_grid(n * m), block_dim=MC_TPB)
    var d_scr = ctx.enqueue_create_buffer[DType.float32](tree_scratch_words(n, m))
    var at = mc_tree_device(ctx, _fp(d_tail), n, m, _fp(d_scr))
    var d_var = answer_words[DType.float32](ctx, var_dst, m, there)
    var d_es = answer_words[DType.float32](ctx, es_dst, m, there)
    ctx.enqueue_function[mc_risk_finish_kernel](d_state.unsafe_ptr(), d_less.unsafe_ptr(), d_scr.unsafe_ptr(),
                                                Int32(at), Int32(k), d_var.unsafe_ptr(), d_es.unsafe_ptr(), Int32(m),
                                                grid_dim=mc_grid(m), block_dim=MC_TPB)
    answer_land(ctx, d_var, var_dst, m, there, MEMBER_F32)
    answer_land(ctx, d_es, es_dst, m, there, MEMBER_F32)
    ctx.synchronize()
    _ = d_state^
    _ = d_less^
    _ = d_kk^
    _ = d_tail^
    _ = d_scr^
    _ = d_var^
    _ = d_es^


def mcrisk_var_device(aa: Int, pp: Int) raises:
    var n = mc_word(pp, 0)
    var m = mc_word(pp, 1)
    var ctx = mcrisk_ctx()
    var lent = mc_word(pp, 3)
    var d_x = lent_words[DType.float32](ctx, mc_word(aa, 0), n * m, _lent(lent, 0))
    _var_es_device(ctx, _fp(d_x), n, m, mc_word(pp, 2), mc_word(aa, 1), mc_word(aa, 2), _lent(lent, 1))
    _ = d_x^


def mcrisk_mcvar_device(aa: Int, pp: Int, ff: Int) raises -> Int:
    """Answers 0, or 1 when the covariance is not positive definite (nothing runs)."""
    var n = mc_word(pp, 0)
    var m = mc_word(pp, 1)
    var a = List[Float32](length=m, fill=Float32(0))
    var prep = mcvar_prepare(mc_fptr(mc_word(aa, 0)), mc_fptr(mc_word(aa, 1)), mc_fptr(mc_word(aa, 2)), m, a)
    if not prep[1]:
        return 1
    var seed = mc_seed(pp, 3)
    var ctx = mcrisk_ctx()
    var d_a = mc_up_f(ctx, Int(a.unsafe_ptr()), m)
    var d_pnl = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[mc_scenario_kernel](d_a.unsafe_ptr(), Int32(m), prep[0], Int32(mc_word(pp, 5)),
                                             mc_f32(ff, 0), seed.lo, seed.hi, d_pnl.unsafe_ptr(), Int32(n),
                                             grid_dim=mc_grid(n), block_dim=MC_TPB)
    if mc_word(aa, 5) != 0:
        ctx.enqueue_copy(dst_ptr=mc_fptr(mc_word(aa, 5)), src_buf=d_pnl)
    _var_es_device(ctx, _fp(d_pnl), n, 1, mc_word(pp, 2), mc_word(aa, 3), mc_word(aa, 4), False)
    _ = len(a)
    _ = d_a^
    _ = d_pnl^
    return 0


# ---------------------------------------------------------------- stress scenarios
def mcrisk_stress_device(aa: Int, pp: Int) raises:
    var s = mc_word(pp, 0)
    var m = mc_word(pp, 1)
    var ctx = mcrisk_ctx()
    var lent = mc_word(pp, 2)
    var d_pos = lent_words[DType.float32](ctx, mc_word(aa, 0), m, _lent(lent, 0))
    var d_sh = lent_words[DType.float32](ctx, mc_word(aa, 1), s * m, _lent(lent, 1))
    var d_dst = answer_words[DType.float32](ctx, mc_word(aa, 2), s, _lent(lent, 2))
    ctx.enqueue_function[mc_stress_kernel](d_pos.unsafe_ptr(), d_sh.unsafe_ptr(), Int32(m), d_dst.unsafe_ptr(),
                                           Int32(s), grid_dim=mc_grid(s), block_dim=MC_TPB)
    answer_land(ctx, d_dst, mc_word(aa, 2), s, _lent(lent, 2), MEMBER_F32)
    ctx.synchronize()
    _ = d_pos^
    _ = d_sh^
    _ = d_dst^


# ---------------------------------------------------------------- copulas
@always_inline
def _lp(address: Int) -> LPtr:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dp(address: Int) -> MutPointer[Float64, MutAnyOrigin]:
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


def _kendall_merged(ctx: DeviceContext, mut d_x: DeviceBuffer[DType.float32], n: Int, d: Int, pairs: Int) raises -> List[Int64]:
    """The four counts of each pair of margins (mcrisk/kendall_merge.mojo), home behind one wait."""
    var d_rows = ctx.enqueue_create_buffer[DType.float32](2 * pairs * n)
    var d_other = ctx.enqueue_create_buffer[DType.float32](2 * pairs * n)
    var units = pairs * km_chunks(n)
    var d_sums = ctx.enqueue_create_buffer[DType.int64](units * KM_SUMS)
    var d_tot = ctx.enqueue_create_buffer[DType.int64](pairs * KT_WORDS)
    ctx.enqueue_function[mc_km_load_kernel](d_x.unsafe_ptr(), Int32(n), Int32(d), d_rows.unsafe_ptr(), Int32(pairs * n),
                                            grid_dim=mc_grid(pairs * n), block_dim=MC_TPB)
    _km_sort[False](ctx, d_rows, d_other, d_sums, n, units)
    ctx.enqueue_function[mc_km_ties_kernel[KM_TIES_A]](d_rows.unsafe_ptr(), Int32(n), d_sums.unsafe_ptr(), Int32(units),
                                                       grid_dim=mc_grid(units), block_dim=MC_TPB)
    ctx.enqueue_function[mc_km_ties_kernel[KM_TIES_BOTH]](d_rows.unsafe_ptr(), Int32(n), d_sums.unsafe_ptr(), Int32(units),
                                                          grid_dim=mc_grid(units), block_dim=MC_TPB)
    _km_sort[True](ctx, d_rows, d_other, d_sums, n, units)
    ctx.enqueue_function[mc_km_ties_kernel[KM_TIES_B]](d_rows.unsafe_ptr(), Int32(n), d_sums.unsafe_ptr(), Int32(units),
                                                       grid_dim=mc_grid(units), block_dim=MC_TPB)
    ctx.enqueue_function[mc_km_total_kernel](d_sums.unsafe_ptr(), Int32(n), d_tot.unsafe_ptr(), Int32(pairs),
                                             grid_dim=mc_grid(pairs), block_dim=MC_TPB)
    var totals = List[Int64](length=pairs * KT_WORDS, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=_lp(Int(totals.unsafe_ptr())), src_buf=d_tot)
    ctx.synchronize()
    _ = d_rows^
    _ = d_other^
    _ = d_sums^
    _ = d_tot^
    return totals^


def _km_sort[BY_B: Bool](ctx: DeviceContext, mut rows: DeviceBuffer[DType.float32], mut other: DeviceBuffer[DType.float32],
                         mut sums: DeviceBuffer[DType.int64], n: Int, units: Int) raises:
    """The rows of every pair sorted, in `rows` again. Enqueued only: the caller names the three buffers after its wait."""
    ctx.enqueue_function[mc_km_block_kernel[BY_B]](rows.unsafe_ptr(), other.unsafe_ptr(), Int32(n), sums.unsafe_ptr(), Int32(units),
                                                   grid_dim=mc_grid(units), block_dim=MC_TPB)
    swap(rows, other)
    var w = KM_BLOCK
    while w < n:  # driver-loop: over the merge levels (log2(n / KM_BLOCK))
        ctx.enqueue_function[mc_km_merge_kernel[BY_B]](rows.unsafe_ptr(), other.unsafe_ptr(), Int32(n), Int32(w), sums.unsafe_ptr(),
                                                       Int32(units), grid_dim=mc_grid(units), block_dim=MC_TPB)
        swap(rows, other)
        w *= 2


def mcrisk_copula_device(aa: Int, pp: Int) raises -> Int:
    """MC_COPULA on the device. Answers 0, or 1 when the correlation matrix is not positive definite."""
    var family = mc_word(pp, 0)
    var task = mc_word(pp, 1)
    var n = mc_word(pp, 2)
    var d = mc_word(pp, 3)
    var seed = mc_seed(pp, 4)
    var raw = mc_fptr(mc_word(aa, 0))
    var ctx = mcrisk_ctx()
    if task == COP_FIT:
        var pairs = d * (d - 1) // 2
        var d_x = mc_up_f(ctx, mc_word(aa, 1), n * d)
        comptime if MCRISK_KENDALL_MERGED:
            var merged = _kendall_merged(ctx, d_x, n, d, pairs)
            if km_counted(merged):
                copula_fit_finish(family, d, n, _lp(Int(merged.unsafe_ptr())), _dp(mc_word(aa, 2)))
                _ = len(merged)
                _ = d_x^
                return 0
        var units = pairs * n
        var d_cnt = ctx.enqueue_create_buffer[DType.int32](units * KT_WORDS)
        ctx.enqueue_function[mc_kt_count_kernel](d_x.unsafe_ptr(), Int32(n), Int32(d), d_cnt.unsafe_ptr(),
                                                 Int32(units), grid_dim=mc_grid(units), block_dim=MC_TPB)
        var cu = pairs * KT_WORDS * kt_chunks(n)
        var d_part = ctx.enqueue_create_buffer[DType.int64](cu)
        ctx.enqueue_function[mc_kt_chunk_kernel](d_cnt.unsafe_ptr(), Int32(n), d_part.unsafe_ptr(), Int32(cu),
                                                 grid_dim=mc_grid(cu), block_dim=MC_TPB)
        var tu = pairs * KT_WORDS
        var d_tot = ctx.enqueue_create_buffer[DType.int64](tu)
        ctx.enqueue_function[mc_kt_total_kernel](d_part.unsafe_ptr(), Int32(n), d_tot.unsafe_ptr(), Int32(tu),
                                                 grid_dim=mc_grid(tu), block_dim=MC_TPB)
        var totals = List[Int64](length=tu, fill=Int64(0))
        ctx.enqueue_copy(dst_ptr=_lp(Int(totals.unsafe_ptr())), src_buf=d_tot)
        ctx.synchronize()
        _ = d_x^
        _ = d_cnt^
        _ = d_part^
        _ = d_tot^
        copula_fit_finish(family, d, n, _lp(Int(totals.unsafe_ptr())), _dp(mc_word(aa, 2)))
        _ = len(totals)
        return 0
    var prm = List[Float32](length=cop_param_words(family, d), fill=Float32(0))
    var df = raw[unsafe_offset=d * d] if family == COP_T else Float32(0)
    if copula_prepare(family, d, raw, raw[unsafe_offset=0], df, prm) != 0:
        return 1
    var d_prm = mc_up_f(ctx, Int(prm.unsafe_ptr()), len(prm))
    if task == COP_RVS:
        var dst = mc_word(aa, 2)  # (below 0: a slot, as the densities' below)
        var d_dst = fold_x_view(dst, n * d) if dst < 0 else ctx.enqueue_create_buffer[DType.float32](n * d)
        ctx.enqueue_function[mc_cop_rvs_kernel](Int32(family), Int32(d), d_prm.unsafe_ptr(), seed.lo, seed.hi,
                                                d_dst.unsafe_ptr(), Int32(n), grid_dim=mc_grid(n), block_dim=MC_TPB)
        if dst > 0:
            ctx.enqueue_copy(dst_ptr=mc_fptr(dst), src_buf=d_dst)
        ctx.synchronize()
        _ = d_dst^
    else:
        var d_x = mc_up_f(ctx, mc_word(aa, 1), n * d)
        var d_work = ctx.enqueue_create_buffer[DType.float32](n * d)
        var dst = mc_word(aa, 2)  # (below 0: a slot, which the launch writes where it lies)
        var d_dst = fold_x_view(dst, n) if dst < 0 else ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_function[mc_cop_density_kernel](Int32(family), Int32(task), Int32(d), d_prm.unsafe_ptr(),
                                                    d_x.unsafe_ptr(), d_work.unsafe_ptr(), d_dst.unsafe_ptr(),
                                                    Int32(n), grid_dim=mc_grid(n), block_dim=MC_TPB)
        if dst > 0:
            ctx.enqueue_copy(dst_ptr=mc_fptr(dst), src_buf=d_dst)
        ctx.synchronize()
        _ = d_x^
        _ = d_work^
        _ = d_dst^
    _ = len(prm)
    _ = d_prm^
    return 0
